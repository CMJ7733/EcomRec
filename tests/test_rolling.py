from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from feedrec.features.rolling import estimate_prior, rolling_table

P = {"is_click": (0.5, 2.0)}


def _log(rows, target="is_click"):
    return pl.DataFrame(rows, schema=["video_id", "date", target], orient="row").with_columns(
        pl.col("date").str.to_date())


def _at(table, day, vid="v1"):
    return table.filter((pl.col("date") == day) & (pl.col("video_id") == vid)).row(0, named=True)


def test_excludes_same_day_and_future():
    log = _log([("v1", "2022-04-08", 1), ("v1", "2022-04-09", 0), ("v1", "2022-04-10", 0)])
    t = rolling_table(log, ["video_id"], ["is_click"], [1, 3], P, "video")
    assert t.filter(pl.col("date") == date(2022, 4, 8)).height == 0
    assert _at(t, date(2022, 4, 9))["video_is_click_1d"] == pytest.approx((1 + 1) / (1 + 2))
    r = _at(t, date(2022, 4, 11))
    assert r["video_is_click_1d"] == pytest.approx((0 + 1) / (1 + 2))
    assert r["video_is_click_3d"] == pytest.approx((1 + 1) / (3 + 2))
    # 1 天窗口为空时回落到先验
    assert _at(t, date(2022, 4, 13))["video_is_click_1d"] == pytest.approx(0.5)


def test_null_target_not_in_denominator():
    log = _log([("v1", "2022-04-08", 1), ("v1", "2022-04-08", None)], "is_skip")
    t = rolling_table(log, ["video_id"], ["is_skip"], [1], {"is_skip": (0.5, 2.0)}, "video")
    assert _at(t, date(2022, 4, 9))["video_is_skip_1d"] == pytest.approx((1 + 1) / (1 + 2))


def test_rank_is_percentile_of_impressions():
    log = _log([("a", "2022-04-08", 1)] + [("b", "2022-04-08", 0)] * 3)
    t = rolling_table(log, ["video_id"], ["is_click"], [1], P, "video")
    day = date(2022, 4, 9)
    assert _at(t, day, "a")["video_imp_rank_1d"] == 0.5
    assert _at(t, day, "b")["video_imp_rank_1d"] == 1.0


def test_matches_naive_recompute(log):
    prior = {"long_view": (0.3, 7.0)}
    t = rolling_table(log, ["video_id"], ["long_view"], [1, 3], prior, "video")
    for r in t.sample(50, seed=1).to_dicts():
        for w in (1, 3):
            h = log.filter(
                (pl.col("video_id") == r["video_id"]) & (pl.col("date") < r["date"])
                & (pl.col("date") >= r["date"] - timedelta(days=w)))
            want = (h["long_view"].sum() + 0.3 * 7) / (h.height + 7)
            assert r[f"video_long_view_{w}d"] == pytest.approx(want, abs=1e-9)


def test_prior_strength_adapts():
    rng = np.random.default_rng(0)
    vid = np.repeat(np.arange(300), 40)

    def strength(p):
        df = pl.DataFrame({"video_id": vid, "is_click": (rng.random(vid.size) < p[vid]).astype(int)})
        return estimate_prior(df, ["video_id"], "is_click")

    mean, tight = strength(np.full(300, 0.3))
    _, loose = strength(rng.beta(1, 2, 300))
    assert mean == pytest.approx(0.3, abs=0.02)
    assert loose == pytest.approx(3, abs=1) and tight > 10 * loose


def test_rank_is_zero_without_impressions_in_window():
    log = _log([("a", "2022-04-08", 1), ("b", "2022-04-10", 0)])
    t = rolling_table(log, ["video_id"], ["is_click"], [1, 3], P, "video")
    row = _at(t, date(2022, 4, 11), "a")
    assert row["video_imp_rank_1d"] == 0.0 and row["video_imp_rank_3d"] == 1.0
    assert _at(t, date(2022, 4, 11), "b")["video_imp_rank_1d"] == 1.0


def test_prior_does_not_depend_on_row_order():
    """浮点求和与顺序有关；末位不同也会改变特征指纹，让已有模型失效"""
    rng = np.random.default_rng(0)
    log = pl.DataFrame({"user_id": rng.integers(0, 20_000, 100_000), "is_click": rng.integers(0, 2, 100_000)})
    priors = {estimate_prior(log.sample(fraction=1.0, shuffle=True, seed=s), ["user_id"], "is_click")
              for s in range(10)}
    assert len(priors) == 1
