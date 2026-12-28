"""M2 报告：用随机生成的预测文件检查，不训练"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.eval import results
from feedrec.eval.bootstrap import CI, bootstrap_composite_diff
from feedrec.eval.calibration import ece
from feedrec.eval.rank_metrics import gauc, user_day_auc
from feedrec.eval.report_m2 import collect_m2, render_m2
from feedrec.eval.results import (
    MTL_MODELS,
    WATCH_MODELS,
    evaluate,
    load_predictions,
    net_run_dir,
    run_dir,
    save_predictions,
    save_run,
)
from feedrec.eval.watch_metrics import top1_duration, user_day_xauc
from feedrec.features.store import feature_dir, write_manifest

TARGETS = ("is_click", "long_view", "is_like", "is_skip")
SPLITS = ("valid", "test_biased", "test_random")
RATES = {"is_click": 0.0, "long_view": -0.7, "is_like": -2.0, "is_skip": -0.5}
# 模型越靠后噪声越小，因此选中 ple
NOISE = {"single": 3.0, "mmoe": 2.0, "mmoe_tab": 1.8, "ple": 0.7, "wt_log": 2.0, "wt_wlr": 1.5, "wt_d2q": 0.8}


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _base(split, n=3000):
    """同一切分的样本与标签对所有模型、种子相同"""
    rng = np.random.default_rng(SPLITS.index(split))
    z = rng.normal(size=n)
    labels = {t: (rng.random(n) < _sigmoid((-1 if t == "is_skip" else 1) * 1.5 * z + RATES[t])).astype(int) for t in TARGETS}
    df = pl.DataFrame({"user_id": rng.integers(0, 200, n), "date": rng.integers(0, 3, n), "tab": rng.integers(0, 2, n),
                       "duration_ms": rng.integers(4000, 60000, n), **labels})
    return z, df.with_columns(is_skip=pl.when(pl.col("tab") == 1).then("is_skip"))


def _joint(model, seed, split):
    z, df = _base(split)
    rng = np.random.default_rng([seed, list(NOISE).index(model)])
    noisy = z + rng.normal(0, NOISE[model], z.size)
    if model in WATCH_MODELS:
        play = df["duration_ms"].to_numpy() * _sigmoid(z)
        df = df.select("user_id", "date", "duration_ms", "long_view").with_columns(
            play_ms=pl.Series(play), score=pl.Series(np.exp(noisy)))
        return df.with_columns(quantile=pl.Series(_sigmoid(noisy))) if model == "wt_d2q" else df
    return df.with_columns(pl.Series(f"p_{t}", _sigmoid((-1 if t == "is_skip" else 1) * noisy + RATES[t])) for t in TARGETS)


def _metrics(model, pred):
    if model in WATCH_MODELS:
        return {"mae": float("nan") if model == "wt_wlr" else 3.5, "n": pred.height}
    out = {}
    for t in TARGETS:
        rows = pred.filter(pl.col(t).is_not_null()).select("user_id", "date", y=t, score=f"p_{t}")
        out |= {f"{t}/{k}": v for k, v in evaluate(rows).items()}
    out["select"] = float(np.mean([out[f"{t}/gauc"] for t in ("is_click", "long_view", "is_skip")]))
    return out | {"n_nets": 4 if model == "single" else 1, "params_total": 1000, "params_non_embedding": 400}


@pytest.fixture
def m2(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "git_sha", lambda: "abc1234")
    monkeypatch.setattr(results, "_log_mlflow", lambda *a: None)
    cfg = load_config("smoke", [f"work_dir={tmp_path}", "n_boot=50"])
    write_manifest(cfg, "build0")
    rng = np.random.default_rng(9)
    pl.DataFrame({"tab": rng.integers(0, 2, 1000), "duration_ms": rng.integers(4000, 60000, 1000)}).write_parquet(
        feature_dir(cfg) / "train.parquet")

    def write(model, seed, split, pred):
        d = net_run_dir(cfg, model, seed)
        save_predictions(d, split, pred)
        save_run(cfg, d, {"model": model, "seed": seed}, split, _metrics(model, pred))

    def rewrite(models, splits, fn):
        for m in models:
            for s in cfg.seeds:
                for sp in splits:
                    write(m, s, sp, fn(load_predictions(net_run_dir(cfg, m, s), sp)))

    for m in NOISE:
        for s in cfg.seeds:
            for sp in SPLITS:
                write(m, s, sp, _joint(m, s, sp))
    for s in cfg.seeds:
        for sp in SPLITS:
            pred = _joint("mmoe", s, sp)
            for t in cfg.targets:
                d = run_dir(cfg, "deepfm", t, s)
                save_predictions(d, sp, pred.select("user_id", "date", y=t, score=f"p_{t}"))
                save_run(cfg, d, {"model": "deepfm", "target": t, "seed": s}, sp, {"n": pred.height})
    return SimpleNamespace(cfg=cfg, write=write, rewrite=rewrite)


def test_report_has_all_tables(m2):
    r = collect_m2(m2.cfg)
    md = render_m2(r)
    for text in ("多目标", "tab 门控", "时长", "校准", "融合", "普通流量", "随机流量", "d2q_quantile", "abc1234",
                 "build0", "参考", *NOISE):
        assert text in md
    assert r["meta"]["selected"] == "ple" and "nan" not in md and "None" not in md


def test_missing_run_is_listed(m2):
    d = net_run_dir(m2.cfg, "wt_wlr", 2026)
    (d / "result.json").unlink()
    with pytest.raises(FileNotFoundError, match="wt_wlr-watch-s2026"):
        collect_m2(m2.cfg)


def test_missing_valid_predictions_are_listed(m2):
    (net_run_dir(m2.cfg, "ple", 42) / "pred_valid.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="ple-multi-s42"):
        collect_m2(m2.cfg)


@pytest.mark.parametrize("splits", [["test_biased"], ["test_random"], ["test_biased", "test_random"]])
def test_mixed_commits_rejected(m2, monkeypatch, splits):
    monkeypatch.setattr(results, "git_sha", lambda: "fff9999")
    models = ["mmoe"] if len(splits) == 2 else list(NOISE)  # 后两种情形：两个测试切分来自不同提交
    m2.rewrite(models, splits, lambda p: p)
    with pytest.raises(ValueError, match="提交"):
        collect_m2(m2.cfg)


def test_selection_and_fitting_use_valid_only(m2):
    """把测试集标签全部翻转，选中的模型、融合权重、单独校准的 tab 都不变"""
    keys = ("selected", "weights", "best_route", "calib_tabs")
    before = collect_m2(m2.cfg)["meta"]
    m2.rewrite(MTL_MODELS, ["test_biased", "test_random"], lambda p: p.with_columns(pl.col(TARGETS) * -1 + 1))
    after = collect_m2(m2.cfg)["meta"]
    assert {k: before[k] for k in keys} == {k: after[k] for k in keys}


def test_insignificant_difference_is_flagged(m2):
    for s in m2.cfg.seeds:
        for sp in SPLITS:
            m2.write("mmoe", s, sp, load_predictions(net_run_dir(m2.cfg, "single", s), sp))
    row = next(x for x in render_m2(collect_m2(m2.cfg)).splitlines() if x.startswith("| mmoe |") and "[" in x)
    assert "无显著差异" in row


def test_skip_metrics_drop_undefined(m2):
    r = collect_m2(m2.cfg)["splits"]["test_biased"]["calibration"]["is_skip"]
    want = []
    for s in m2.cfg.seeds:
        p = load_predictions(net_run_dir(m2.cfg, "ple", s), "test_biased").filter(pl.col("is_skip").is_not_null())
        want.append(ece(p["is_skip"].to_numpy(), p["p_is_skip"].to_numpy(), m2.cfg.calib.n_bins))
    assert r[0]["method"] == "不校准" and r[0]["ece"][0] == pytest.approx(np.mean(want))


def test_composite_diff_matches_table(m2):
    """三个目标的有效用户不同；差值必须等于表中两行三项平均之差"""
    r = collect_m2(m2.cfg)
    for split in r["splits"].values():
        rows = {x["route"]: x for x in split["fusion"]["rows"]}
        want = rows["fusion"]["composite"] - rows[r["meta"]["best_route"]]["composite"]
        assert split["fusion"]["diff"]["composite"].mean == pytest.approx(want, abs=1e-12)


def test_composite_bootstrap_keeps_partially_valid_groups():
    """用户 1 只对目标 a 有效，用户 2 只对目标 b 有效：内连接会得到空表"""
    def t(user, auc):
        return pl.DataFrame({"user_id": [user], "date": [0], "auc": [auc], "n": [4]})

    ci = bootstrap_composite_diff({"a": [t(1, 0.8)], "b": [t(2, 0.6)]}, {"a": [t(1, 0.5)], "b": [t(2, 0.5)]}, 20)
    assert ci.mean == pytest.approx(0.2)


def test_composite_bootstrap_ignores_empty_resamples():
    """小样本下某次重采样可能抽不到某目标的任何有效用户，区间不能因此变成 nan"""
    def t(auc):
        return pl.DataFrame({"user_id": [1], "date": [0], "auc": [auc], "n": [4]})

    many = pl.DataFrame({"user_id": range(5), "date": 0, "auc": 0.6, "n": 4})
    ci = bootstrap_composite_diff({"a": [t(0.8)], "b": [many]}, {"a": [t(0.5)], "b": [many]}, 200)
    assert np.isfinite(ci).all()


def test_nan_is_dash(m2):
    m2.rewrite(MTL_MODELS, ["test_biased"], lambda p: p.with_columns(is_like=0))
    for s in m2.cfg.seeds:  # 标签来自同一份数据，M1 的预测文件也要一致
        d = run_dir(m2.cfg, "deepfm", "is_like", s)
        save_predictions(d, "test_biased", load_predictions(d, "test_biased").with_columns(y=0))
    md = render_m2(collect_m2(m2.cfg))
    assert "—" in md and "nan" not in md


def test_long_view_gauc_matches_direct_computation(m2):
    row = collect_m2(m2.cfg)["splits"]["test_random"]["watch"][0]
    want = []
    for s in m2.cfg.seeds:
        p = load_predictions(net_run_dir(m2.cfg, "wt_log", s), "test_random")
        want.append(gauc(user_day_auc(*(p[c].to_numpy() for c in ("long_view", "score", "user_id", "date")))))
    assert row["model"] == "wt_log" and row["long_view"].mean == pytest.approx(np.mean(want))


def test_models_may_be_trained_on_different_commits(m2, monkeypatch):
    """与 M1 一致：同一模型的各种子必须同一提交，不同模型可以不同"""
    monkeypatch.setattr(results, "git_sha", lambda: "old0000")
    m2.rewrite(["ple"], ["valid"], lambda p: p)
    assert collect_m2(m2.cfg)["meta"]["runs"]["ple"]["train_sha"] == "old0000"


def test_undefined_selection_score_is_rejected(m2):
    """没有选模指标的模型不能参与比较：max 遇到 nan 时结果取决于顺序"""
    m2.rewrite(["single"], ["valid"], lambda p: p.with_columns(is_click=0))
    with pytest.raises(ValueError, match="single"):
        collect_m2(m2.cfg)


def test_watch_references(m2):
    """没有参照就看不出时长模型是否比简单规则好；常数只能取自验证集"""
    r = collect_m2(m2.cfg)
    split = r["splits"]["test_random"]
    d = net_run_dir(m2.cfg, "wt_log", m2.cfg.seeds[0])
    p, valid = load_predictions(d, "test_random"), load_predictions(d, "valid")
    play, dur, u, day = (p[c].to_numpy() for c in ("play_ms", "duration_ms", "user_id", "date"))
    ref, const = split["watch_layers"], valid["play_ms"].median()
    assert ref["constant"] == pytest.approx(const / 1000)
    assert ref["constant_mae"] == pytest.approx(np.abs(play - const).mean() / 1000)
    assert ref["true_top1_duration"] == pytest.approx(top1_duration(play, dur, u, day)[0] / 1000)
    row = next(x for x in split["watch"] if x["model"] == "duration_only")
    assert row["xauc"].mean == pytest.approx(gauc(user_day_xauc(play, dur, u, day)))
    assert "说明排序偏向长视频" not in render_m2(r)


def test_compares_with_m1_deepfm(m2):
    """夹具中 DeepFM 的预测与 mmoe 相同，差值必须为 0"""
    r = collect_m2(m2.cfg)
    for split in r["splits"].values():
        assert set(split["vs_m1"]) == set(m2.cfg.targets)
        for rows in split["vs_m1"].values():
            assert rows[0]["model"] == "deepfm" and rows[0]["diff"] is None
            assert next(x for x in rows if x["model"] == "mmoe")["diff"].mean == 0
            assert next(x for x in rows if x["model"] == "ple")["diff"].mean > 0


def test_missing_m1_run_is_listed(m2):
    (run_dir(m2.cfg, "deepfm", "long_view", 42) / "result.json").unlink()
    with pytest.raises(FileNotFoundError, match="deepfm-long_view-s42"):
        collect_m2(m2.cfg)


FLAG = "（种子方向不一致）"  # 说明文字里另有一处不带括号的
SIGNIFICANT, MIXED = CI(-0.002, -0.003, -0.001), [-0.008, 0.003]


def _agreeing(report):
    """把报告中全部差值改成区间不含 0 且种子同号，之后逐处改动才能定位"""
    def fix(row, diff, seeds):
        if row[diff] is not None:
            row[diff], row[seeds] = SIGNIFICANT, [-0.001, -0.002]

    for split in report["splits"].values():
        for key in ("multitask", "tab_gate", "vs_m1"):
            for rows in split[key].values():
                for row in rows:
                    fix(row, "diff", "seed_diffs")
        for row in split["watch"]:
            fix(row, "xauc_diff", "xauc_seed_diffs")
            fix(row, "long_view_diff", "long_view_seed_diffs")
        f = split["fusion"]
        for k in f["diff"]:
            f["diff"][k], f["seed_diffs"][k] = SIGNIFICANT, [-0.001, -0.002]
    return report


def test_agreeing_seeds_are_not_flagged(m2):
    assert FLAG not in render_m2(_agreeing(collect_m2(m2.cfg)))


@pytest.mark.parametrize("place", ["multitask", "xauc", "long_view", "fusion"])
def test_mixed_seed_signs_are_flagged(m2, place):
    """区间不含 0 但种子方向不一致时，报告必须注明；含 0 时只写无显著差异"""
    r = _agreeing(collect_m2(m2.cfg))
    data = r["splits"]["test_random"]
    target, key = {"multitask": (data["multitask"]["long_view"][1], "seed_diffs"),
                   "xauc": (data["watch"][1], "xauc_seed_diffs"),
                   "long_view": (data["watch"][1], "long_view_seed_diffs"),
                   "fusion": (data["fusion"]["seed_diffs"], "composite")}[place]
    target[key] = MIXED
    assert render_m2(r).count(FLAG) == 1


def test_seed_diffs_average_to_the_diff(m2):
    """各种子有效用户相同，差值的种子平均必须等于区间中心"""
    data = collect_m2(m2.cfg)["splits"]["test_random"]
    f, w = data["fusion"], data["watch"][1]
    pairs = [(f["diff"][k], f["seed_diffs"][k]) for k in f["diff"]]
    pairs += [(w["xauc_diff"], w["xauc_seed_diffs"]), (w["long_view_diff"], w["long_view_seed_diffs"])]
    for ci, seeds in pairs:
        assert len(seeds) == len(m2.cfg.seeds) and np.mean(seeds) == pytest.approx(ci.mean)
