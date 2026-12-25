"""M2 网络的训练编排：联合预测、断点续训、跳过与防泄露"""
from __future__ import annotations

import shutil
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from feedrec.config import load_config
from feedrec.data.schema import TARGETS
from feedrec.eval.results import (
    WATCH_MODELS,
    is_done,
    load_predictions,
    load_result,
    net_run_dir,
)
from feedrec.features.pipeline import INPUT_COLUMNS
from feedrec.features.store import write_manifest
from feedrec.rank import net_run, trainer
from feedrec.rank.net_run import WatchRunner, run_net


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    """本机测试只用 CPU：MPS 上断点续训无法逐位复现"""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer, "pick_device", lambda: torch.device("cpu"))
        yield


@pytest.fixture(scope="module")
def splits(tables, feats, pipe):
    """与 03_features.py 写出的列相同"""
    df = tables[0]
    rand = pipe.transform(df.filter((pl.col("split") == "test") & (pl.col("is_rand") == 1)))
    cols = [*INPUT_COLUMNS, "time_ms", *TARGETS, *pipe.dense, *pipe.sparse]
    return {k: v.select(cols) for k, v in (feats | {"test_random": rand}).items()}


@pytest.fixture
def make_env(tmp_path, pipe, splits, interim_dir):
    def f(name="work", *overrides):
        work = tmp_path / name
        (work / "interim").mkdir(parents=True)
        shutil.copy(interim_dir / "log.parquet", work / "interim")
        cfg = load_config("smoke", [f"work_dir={work}", "features.use_user_table=true", *overrides])
        write_manifest(cfg, "build0")
        return SimpleNamespace(
            cfg=cfg, load=splits.__getitem__,
            run=lambda model, stage, load=splits.__getitem__: run_net(cfg, pipe, load, model, 42, stage),
            dir=lambda model: net_run_dir(cfg, model, 42),
            pred=lambda model, split: load_predictions(net_run_dir(cfg, model, 42), split),
            metrics=lambda model, split: load_result(net_run_dir(cfg, model, 42))["metrics"][split])
    return f


@pytest.fixture
def env(make_env):
    return make_env()


def test_joint_predictions_cover_all_rows(env):
    env.run("mmoe", "valid")
    pred, df = env.pred("mmoe", "valid"), env.load("valid")
    keys = ["user_id", "date", "tab", "duration_ms"]
    assert pred.select(keys).equals(df.select(keys))
    assert pred["is_skip"].null_count() == df["is_skip"].null_count() > 0
    assert all(pred[f"p_{t}"].is_between(0, 1).all() for t in TARGETS)


def test_metrics_skip_undefined_labels(env):
    env.run("ple", "valid")
    m = env.metrics("ple", "valid")
    assert m["is_skip/n"] == env.load("valid")["is_skip"].count() < m["is_click/n"]
    assert m["select"] == pytest.approx(np.mean([m[f"{t}/gauc"] for t in ("is_click", "long_view", "is_skip")]))


def test_single_trains_one_net_per_target(env):
    env.run("single", "valid")
    env.run("mmoe", "valid")
    assert set(torch.load(env.dir("single") / "net.pt")) == set(TARGETS)
    assert set(torch.load(env.dir("mmoe") / "net.pt")) == {"multi"}
    single, mmoe = env.metrics("single", "valid"), env.metrics("mmoe", "valid")
    assert (single["n_nets"], mmoe["n_nets"]) == (4, 1)
    assert single["params_total"] > single["params_non_embedding"] > 0
    assert not list(env.dir("single").glob("ckpt_*"))


def test_test_stage_only_predicts(env, monkeypatch):
    env.run("mmoe", "valid")
    monkeypatch.setattr(net_run, "train_model", lambda *a, **k: pytest.fail("测试阶段不应训练"))
    env.run("mmoe", "test")
    assert is_done(env.dir("mmoe"), "test_biased") and is_done(env.dir("mmoe"), "test_random")


def test_test_before_valid_raises(env):
    with pytest.raises(FileNotFoundError, match="stage=valid"):
        env.run("mmoe", "test")


def test_single_resumes_after_interrupt(make_env, monkeypatch):
    """第 3 个目标训练 1 轮后断开：前两个不重训，最终权重与不中断时一致"""
    full, cut = make_env("full"), make_env("cut")
    full.run("single", "valid")
    real, calls, touched = net_run.train_model, [], {}

    def interrupted(model, train, valid, cfg, ckpt_dir, seed, *a):
        calls.append(ckpt_dir.name)
        if len(calls) == 3:
            real(model, train, valid, _with_epochs(cfg, 1), ckpt_dir, seed, *a)
            raise KeyboardInterrupt
        return real(model, train, valid, cfg, ckpt_dir, seed, *a)

    monkeypatch.setattr(net_run, "train_model", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cut.run("single", "valid")

    def watched(model, train, valid, cfg, ckpt_dir, seed, *a):
        f = ckpt_dir / "last.pt"
        before = f.stat().st_mtime_ns if f.exists() else None
        out = real(model, train, valid, cfg, ckpt_dir, seed, *a)
        touched[ckpt_dir.name] = f.stat().st_mtime_ns != before
        return out

    monkeypatch.setattr(net_run, "train_model", watched)
    cut.run("single", "valid")
    assert list(touched.values()) == [False, False, True, True]
    a, b = (torch.load(e.dir("single") / "net.pt") for e in (full, cut))
    assert all(torch.equal(a[n][k], b[n][k]) for n in a for k in a[n])


def _with_epochs(cfg, n):
    from omegaconf import OmegaConf
    return OmegaConf.merge(cfg, {"epochs": n})


def test_finished_run_is_skipped(env, monkeypatch):
    env.run("mmoe", "valid")
    before = (env.dir("mmoe") / "net.pt").stat().st_mtime_ns
    monkeypatch.setattr(net_run, "train_model", lambda *a, **k: pytest.fail("不应重训"))
    env.run("mmoe", "valid")
    assert (env.dir("mmoe") / "net.pt").stat().st_mtime_ns == before


def test_outcomes_never_reach_the_network(env):
    """翻转当次曝光的全部标签，预测不变"""
    env.run("mmoe_tab", "valid")
    env.run("mmoe_tab", "test")
    before = env.pred("mmoe_tab", "test_biased")
    (env.dir("mmoe_tab") / "pred_test_biased.parquet").unlink()
    env.run("mmoe_tab", "test", lambda s: env.load(s).with_columns(pl.col(TARGETS) * -1 + 1))
    after = env.pred("mmoe_tab", "test_biased")
    p = [f"p_{t}" for t in TARGETS]
    assert after.select(p).equals(before.select(p)) and not after["is_click"].equals(before["is_click"])


@pytest.mark.parametrize("model", WATCH_MODELS)
def test_watch_only_uses_single_column(env, model):
    env.run(model, "valid")
    env.run(model, "test")
    for split in ("valid", "test_random"):
        pred, df = env.pred(model, split), env.load(split).filter(pl.col("tab") == 1)
        assert pred["user_id"].equals(df["user_id"]) and pred["score"].is_finite().all()
        assert ("quantile" in pred.columns) == (model == "wt_d2q")
    m = env.metrics(model, "valid")
    assert 0.5 < m["xauc"] < 1 and 0 < m["long_view_gauc"] < 1
    assert (m["mae"] is None) == (model == "wt_wlr")


def _fixed_output(env, pipe, monkeypatch, model, values):
    df = env.load("valid").head(len(values)).with_columns(play_time_ms=pl.lit(2000))
    monkeypatch.setattr(net_run, "predict", lambda *a, **k: np.array(values, dtype=np.float32)[:, None].astype(np.float64))
    r = WatchRunner(env.cfg, pipe, model)
    r._nets["watch"] = r._build("watch")
    return r, r.predict(df)


def test_large_logits_stay_finite_and_ordered(env, pipe, monkeypatch):
    _, pred = _fixed_output(env, pipe, monkeypatch, "wt_wlr", [90, 91])
    assert pred["score"].is_finite().all() and pred["score"][0] < pred["score"][1]


def test_log_mae_clips_but_score_does_not(env, pipe, monkeypatch):
    r, pred = _fixed_output(env, pipe, monkeypatch, "wt_log", [-0.5, -0.2])
    assert pred["score"][0] < pred["score"][1] < 0
    assert r.metrics(pred)["mae"] == pytest.approx(2.0)


def test_d2q_transform_fitted_on_train_only(make_env):
    a, b = make_env("a"), make_env("b")
    f = b.cfg.work_dir + "/interim/log.parquet"
    late = pl.col("date") > pl.date(2022, 4, 24)
    pl.read_parquet(f).with_columns(
        play_time_ms=pl.when(late).then(pl.col("play_time_ms") * 9 + 1).otherwise("play_time_ms")).write_parquet(f)
    for e in (a, b):
        e.run("wt_d2q", "valid")
    assert (a.dir("wt_d2q") / "d2q.json").read_text() == (b.dir("wt_d2q") / "d2q.json").read_text()
    assert not a.pred("wt_d2q", "valid")["play_ms"].equals(b.pred("wt_d2q", "valid")["play_ms"])
