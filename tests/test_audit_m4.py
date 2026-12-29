from __future__ import annotations

import json
from datetime import date

import polars as pl
import pytest

from feedrec.data.audit_m4 import cold_shares, history_length, render_audit_m4, run_audit_m4
from feedrec.recall.data import new_long_views


def _log(rows):
    """rows：(用户, 视频, 日, 长播, 随机)，4 月；time_ms 按行递增"""
    return pl.DataFrame(rows, schema=["user_id", "video_id", "day", "long_view", "is_rand"], orient="row").with_columns(
        date=pl.date(2022, 4, pl.col("day")), time_ms=pl.int_range(pl.len())).drop("day")


def test_history_counts_exclude_same_day():
    log = _log([(1, v, 25, 0, 0) for v in range(3)] + [(1, v, 26, 0, 0) for v in (7, 8)])
    got = history_length(log).sort("time_ms")
    assert got["history"].to_list() == [0, 0, 0, 3, 3]


def test_random_traffic_is_not_history():
    log = _log([(1, 5, 25, 1, 1), (1, 6, 25, 0, 0), (1, 7, 26, 0, 0)])
    assert history_length(log).sort("time_ms")["history"].to_list() == [0, 1]


def test_new_long_views_by_hand():
    log = _log([
        (1, 10, 24, 0, 0),                   # 视频 10 被用户 1 看过
        (2, 11, 24, 0, 0), (2, 11, 24, 0, 0),
        (2, 14, 24, 0, 1),                   # 随机曝光：算看过，不算热度
        (1, 10, 25, 1, 0),                   # 看过，不算
        (1, 11, 25, 0, 0), (1, 11, 25, 1, 0), (1, 11, 25, 1, 0),  # 当天先未长播后长播，去重
        (1, 12, 25, 1, 0),                   # 从未出现过
        (1, 13, 25, 1, 1),                   # 随机流量的长播不算
        (2, 14, 25, 1, 0),                   # 随机流量里看过，不算
        (1, 14, 25, 1, 0),                   # 只有随机曝光，热度为 0
    ])
    got = new_long_views(log, date(2022, 4, 25), date(2022, 4, 25)).sort("video_id")
    assert got.select("user_id", "video_id", "n_prior").rows() == [(1, 11, 2), (1, 12, 0), (1, 14, 0)]


def test_cold_share_by_hand():
    truth = pl.DataFrame({"n_prior": [0, 0, 1, 4, 5, 19, 20, 500]})
    assert cold_shares(truth, [1, 5, 20]) == pytest.approx({"0": .25, "1–4": .25, "5–19": .25, "≥20": .25})


def test_full_audit_is_serializable_and_rendered(tables, interim_dir, cfg):
    captions = pl.read_parquet(interim_dir / "captions.parquet")
    result = run_audit_m4(tables[0], tables[2], captions, cfg)
    json.dumps(result)
    assert result["videos"]["with_caption"] == pytest.approx(294 / 300)  # 5 个没有记录，1 个为空
    assert result["videos"]["upload_after_exposure"] == 0
    assert set(result["truth"]) == {"valid", "test"}
    for shares in result["truth"].values():
        assert sum(shares["shares"].values()) == pytest.approx(1)
    md = render_audit_m4(result)
    assert "历史长度" in md and "None" not in md and "nan" not in md
