"""D2Q 分位变换、XAUC 与播放时长对齐"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.eval.rank_metrics import user_day_auc
from feedrec.eval.watch_metrics import top1_duration, user_day_xauc
from feedrec.features.store import attach_play_time
from feedrec.quality.contracts import DataContractViolation
from feedrec.rank.watch import D2QTransform


def _duration_and_play(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    dur = rng.integers(4000, 60000, n)
    return dur, dur * rng.uniform(0.01, 1.2, n)


def test_d2q_removes_duration():
    dur, play = _duration_and_play()
    q = D2QTransform(5).fit(play, dur).to_quantile(play, dur)
    assert abs(np.corrcoef(dur, q)[0, 1]) < 0.05 < 0.4 < np.corrcoef(dur, play)[0, 1]


def test_d2q_round_trip():
    dur, play = _duration_and_play()
    t = D2QTransform(1).fit(play, dur)
    err = np.abs(t.to_ms(t.to_quantile(play, dur), dur) - play)
    assert np.quantile(err, 0.99) < 200


def test_d2q_ties_take_midpoint():
    dur, play = _duration_and_play()
    play[:10_000] = 0
    q = D2QTransform(1).fit(play, dur).to_quantile(play, dur)
    assert q[:10_000] == pytest.approx(0.25, abs=0.01)


def test_d2q_out_of_range_duration():
    dur, play = _duration_and_play()
    t = D2QTransform(5).fit(play, dur)
    q = t.to_quantile(np.array([0.0, 1e9]), np.array([1, 10**9]))
    np.testing.assert_array_equal(q, [0, 1])
    assert np.isfinite(t.to_ms(q, np.array([1, 10**9]))).all()


def test_d2q_handles_many_equal_durations():
    """大量视频时长相同，部分分位点重合，不能产生空桶"""
    dur, play = np.array([5000] * 90 + [9000] * 10), np.arange(100.0)
    t = D2QTransform(10).fit(play, dur)
    assert np.isfinite(t.to_quantile(play, dur)).all()


def test_d2q_save_load(tmp_path):
    dur, play = _duration_and_play()
    a = D2QTransform(5).fit(play, dur)
    a.save(tmp_path / "d2q.json")
    b = D2QTransform.load(tmp_path / "d2q.json")
    q = a.to_quantile(play, dur)
    np.testing.assert_array_equal(b.to_quantile(play, dur), q)
    np.testing.assert_array_equal(b.to_ms(q, dur), a.to_ms(q, dur))


def test_xauc_known_value():
    t = user_day_xauc([1., 2, 3, 3, 5, 5], [1., 3, 2, 2, 7, 8], [1, 1, 1, 1, 2, 2], [0] * 6)
    assert t.rows() == [(1, 0, pytest.approx(0.6), 4)]  # 用户 2 没有可比样本对


def test_xauc_equals_auc_on_binary_labels():
    rng = np.random.default_rng(1)
    y, s, u, d = rng.integers(0, 2, 5000), rng.random(5000).round(1), rng.integers(0, 200, 5000), rng.integers(0, 3, 5000)
    a, b = user_day_auc(y, s, u, d), user_day_xauc(y, s, u, d)
    assert a.select("user_id", "date", "n").equals(b.select("user_id", "date", "n"))
    np.testing.assert_allclose(a["auc"], b["auc"], atol=1e-12)


def test_top1_duration():
    got = top1_duration([.9, .1, .5, .5, 1.], [30, 10, 20, 40, 99], [1, 1, 2, 2, 3], [0] * 5)
    assert got == (30.0, 25.0)


@pytest.fixture
def work(tmp_path, tables):
    (tmp_path / "interim").mkdir()
    df = tables[0].filter((pl.col("split") == "valid") & (pl.col("is_rand") == 0))
    return load_config("smoke", [f"work_dir={tmp_path}"]), tmp_path / "interim/log.parquet", df


def test_attach_play_time_matches_log(work, log):
    cfg, path, df = work
    log.write_parquet(path)
    out = attach_play_time(cfg, "valid", df.drop("play_time_ms"))
    assert out["play_time_ms"].equals(df["play_time_ms"])


@pytest.mark.parametrize("change", ["reorder", "missing"])
def test_attach_play_time_rejects_misaligned_log(work, log, change):
    """重跑过 01 或换了数据：必须报错，不能静默错配"""
    cfg, path, df = work
    (log.reverse() if change == "reorder" else log.filter(pl.col("video_id") != df["video_id"][0])).write_parquet(path)
    with pytest.raises(DataContractViolation, match="valid"):
        attach_play_time(cfg, "valid", df.drop("play_time_ms"))


def test_attach_play_time_detects_swapped_ties(work, log):
    """真实日志中有用户、视频、时间都相同的行；它们的顺序变了，也不能把播放时长配错"""
    cfg, path, df = work
    twin = log.filter((pl.col("time_ms") == df["time_ms"][0]) & (pl.col("user_id") == df["user_id"][0])).head(1)
    other = twin.with_columns(long_view=1 - pl.col("long_view"), play_time_ms=pl.col("play_time_ms") + 5000)
    rest = df.slice(1).select(twin.columns)
    pl.concat([other, twin, rest]).write_parquet(path)
    features = pl.concat([twin, other, rest]).drop("play_time_ms")
    with pytest.raises(DataContractViolation, match="valid"):
        attach_play_time(cfg, "valid", features)
