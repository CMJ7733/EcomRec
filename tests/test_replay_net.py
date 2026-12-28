"""全候选打分与名次"""
from __future__ import annotations

import shutil
from datetime import date

import numpy as np
import polars as pl
import pytest
import torch
from conftest import work_cfg

from feedrec.eval import results
from feedrec.eval.debias_runs import debias_run_dir, replay_file, select_variants, variants
from feedrec.eval.replay import candidate_videos
from feedrec.features.debias import build_debias_features, debias_dir, density_key
from feedrec.features.pipeline import build_pipeline
from feedrec.features.store import feature_dir
from feedrec.rank import replay, trainer
from feedrec.rank.debias import train_debias
from feedrec.rank.multitask import build_net
from feedrec.rank.replay import replay_ranks, run_replay
from feedrec.utils.io import write_json


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    with pytest.MonkeyPatch.context() as mp:
        for m in (trainer, replay):
            mp.setattr(m, "pick_device", lambda: torch.device("cpu"))
        mp.setattr(results, "_log_mlflow", lambda *a: None)
        yield


@pytest.fixture(scope="module")
def small(cfg, tables, pipe):
    """12 个用户的日志与两个随机初始化的网络"""
    torch.manual_seed(0)
    nets = {n: build_net(cfg, "single", pipe, 1).eval() for n in ("a", "b")}
    return cfg, pipe, nets, tables[0].filter(pl.col("user_id") < 12)


def _exposures(log):
    return log.filter((pl.col("split") == "test") & (pl.col("is_rand") == 1))


def test_ranks_match_brute_force(small):
    """与逐用户 transform 后排序的结果完全一致；重复曝光逐条保留"""
    cfg, pipe, nets, log = small
    got, videos = replay_ranks(cfg, pipe, nets, log), candidate_videos(log)
    want = _exposures(log)
    for name, net in nets.items():
        assert got[name].height == want.height
        for user in want["user_id"].unique():
            f = pipe.transform(videos.with_columns(
                user_id=pl.lit(user), date=pl.lit(date(2022, 4, 30)), hour=pl.lit(cfg.debias.replay.hour), tab=pl.lit(1)))
            with torch.no_grad():
                s = net(torch.tensor(f.select(pipe.dense).to_numpy(), dtype=torch.float32),
                        torch.tensor(f.select(pipe.sparse).to_numpy(), dtype=torch.long)).squeeze(-1).numpy()
            order = {v: i + 1 for i, v in enumerate(videos["video_id"].gather(np.argsort(-s)))}
            mine = got[name].filter(pl.col("user_id") == user)
            assert mine["rank"].to_list() == [order[v] for v in mine["video_id"]]
    cols = ["user_id", "video_id", "date", "long_view"]
    assert got["a"].select(cols).sort(cols).equals(want.select(cols).sort(cols))


def test_ranks_do_not_depend_on_chunk_size(small):
    cfg, pipe, nets, log = small
    other = cfg.copy()
    other.debias.replay.users_per_chunk = 5
    a, b = replay_ranks(cfg, pipe, nets, log), replay_ranks(other, pipe, nets, log)
    assert all(a[n].equals(b[n]) for n in nets)


def test_uses_only_history_before_test(small, tables):
    """改动 4/30 及以后的日志标签并重建滚动统计，名次不变"""
    cfg, pipe, nets, log = small
    df, users, videos = tables
    late = pl.col("date") >= date(2022, 4, 30)
    flipped = df.with_columns(pl.when(late).then(1 - pl.col(c)).otherwise(c).alias(c) for c in ("is_click", "long_view", "is_like"))
    after = replay_ranks(cfg, build_pipeline(cfg, flipped, users, videos), nets, log)
    before = replay_ranks(cfg, pipe, nets, log)
    assert all(before[n].equals(after[n]) for n in nets)


def test_constant_scores_hit_nothing(small):
    """全部同分时取最差名次，Top-K 命中为 0"""
    cfg, pipe, _, log = small

    class Constant(torch.nn.Module):
        def forward(self, dense, sparse):
            return torch.zeros(dense.shape[0], 1)

    r = replay_ranks(cfg, pipe, {"c": Constant()}, log)["c"]
    assert (r["rank"] == candidate_videos(log).height).all()


def test_existing_replay_is_skipped(feature_work, tmp_path, pipe, monkeypatch):
    shutil.copytree(feature_work, tmp_path / "work")
    cfg = work_cfg(tmp_path / "work", "debias.seeds=[42]", "debias.finetune.lrs=[0.001]", "debias.weight_caps=[5]")
    build_debias_features(cfg)
    tab = pl.read_parquet(feature_dir(cfg) / "train.parquet", columns=["tab"])
    tab.select(weight=pl.when(pl.col("tab") == 1).then(1.0)).write_parquet(debias_dir(cfg) / "weights.parquet")
    write_json({"key": density_key(cfg), "auc": 0.7}, debias_dir(cfg) / "density.json")
    train_debias(cfg, pipe)
    run_replay(cfg, pipe)
    files = [replay_file(cfg, debias_run_dir(cfg, v, 42)) for v in select_variants(cfg).values()]
    assert all(f.exists() for f in files)
    assert sum(replay_file(cfg, debias_run_dir(cfg, v, 42)).exists() for v in variants(cfg)) == len(files)

    seen = []
    real = replay.replay_ranks
    monkeypatch.setattr(replay, "replay_ranks", lambda c, p, nets, log: seen.append(len(nets)) or real(c, p, nets, log))
    files[0].unlink()
    run_replay(cfg, pipe)
    run_replay(cfg, pipe)
    assert seen == [1]  # 只补缺的那个；全部存在时不再计算
