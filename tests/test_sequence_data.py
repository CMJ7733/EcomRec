from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.sequence import (
    build_sequence_data,
    check_cutoff,
    event_table,
    load_events,
    load_pointers,
    pointers,
    seq_build_id,
)
from feedrec.features.store import SPLIT_FILTERS, feature_dir, fingerprint, write_manifest
from feedrec.quality.contracts import DataContractViolation


def _features(cfg, split):
    return pl.read_parquet(feature_dir(cfg) / f"{split}.parquet")


@pytest.fixture(scope="module")
def std(tables):
    return tables[0].filter(pl.col("is_rand") == 0)


def test_pointers_by_hand():
    """第 1 天 3 条；第 2 天先有同一毫秒的 2 条，再有 1 条更晚的。另一个用户排在前面"""
    events = pl.DataFrame({"user_id": [1, 2, 2, 2, 2, 2, 2], "day": [9, 1, 1, 1, 2, 2, 2],
                           "time_ms": [900, 10, 11, 12, 20, 20, 25],
                           "known_ms": [900, 10, 11, 12, 20, 20, 25]})
    rows = pl.DataFrame({"user_id": [2, 2, 2, 3], "date": [date(1970, 1, 3)] * 4, "time_ms": [20, 20, 25, 25]})
    got = pointers(events, rows)
    assert got["seq_start"].to_list() == [1, 1, 1, 0]
    assert got["seq_end"].to_list() == [4, 4, 4, 0]
    assert got["seq_end_rt"].to_list() == [4, 4, 6, 0]  # 同一毫秒的两条互相看不到；没出现过的用户为空区间
    assert got["seq_time"].to_list() == [20, 20, 25, 25]


def test_realtime_history_hides_unfinished_feedback():
    """A 在 100 毫秒曝光、播放到 400；B、C 在它播完之前曝光。A 播完前结果未知，它之后的事件也一并不可见"""
    events = pl.DataFrame({"user_id": 1, "day": [1, 2, 2, 2], "time_ms": [10, 100, 110, 300], "known_ms": [10, 400, 400, 400]})
    rows = pl.DataFrame({"user_id": 1, "date": date(1970, 1, 3), "time_ms": [110, 300, 400, 401]})
    assert pointers(events, rows)["seq_end_rt"].to_list() == [1, 1, 1, 4]


def test_realtime_history_always_covers_earlier_days():
    """前一天异常长的播放不应让实时组看到的比前一天截止的还少"""
    events = pl.DataFrame({"user_id": 1, "day": [1, 1], "time_ms": [10, 20], "known_ms": [9999, 9999]})
    got = pointers(events, pl.DataFrame({"user_id": [1], "date": [date(1970, 1, 3)], "time_ms": [50]}))
    assert got["seq_end"].to_list() == got["seq_end_rt"].to_list() == [2]


def test_known_time_is_the_latest_finish_so_far(pipe, std):
    rows = pl.concat([std[:1]] * 3).with_columns(time_ms=pl.Series([0, 10, 20]), play_time_ms=pl.Series([15, 0, 30]))
    assert event_table(rows, pipe)["known_ms"].to_list() == [15, 15, 50]


def test_feedback_priority(pipe, std):
    row = std[:1].with_columns(is_like=0, long_view=0, is_skip=0, is_click=0)
    rows = pl.concat([row.with_columns(**v) for v in (
        {"is_like": 1, "long_view": 1, "is_click": 1}, {"long_view": 1, "is_click": 1},
        {"is_skip": 1, "is_click": 1}, {"is_click": 1}, {"is_skip": pl.lit(None, dtype=pl.Int64)})],
        how="vertical_relaxed").with_columns(time_ms=pl.int_range(5, dtype=pl.Int64))
    assert event_table(rows, pipe)["feedback"].to_list() == [5, 4, 3, 2, 1]


def test_pointers_align_with_feature_rows(built):
    build_sequence_data(built)
    events = load_events(built)
    for split in ("train", "valid", "test_biased"):
        ptr, rows = load_pointers(built, split), _features(built, split)
        own = events[ptr["event_row"]]
        for c in ("user_id", "time_ms", "long_view", "video_id_idx"):
            assert own[c].equals(rows[c].cast(own.schema[c])), (split, c)
        check_cutoff(events, ptr, rows, n=rows.height)


def test_random_rows_point_into_standard_history(built):
    build_sequence_data(built)
    ptr = load_pointers(built, "test_random")
    assert ptr["event_row"].null_count() == ptr.height
    assert (ptr["seq_end"] > ptr["seq_start"]).all()
    check_cutoff(load_events(built), ptr, _features(built, "test_random"))


def test_truncated_log_gives_the_same_history(pipe, std):
    """只用样本日期之前的日志重建，取到的历史内容不变：离线与在线一致"""
    day = date(2022, 5, 3)
    rows = std.filter(pl.col("date") == day).head(50)
    full, past = event_table(std, pipe), event_table(std.filter(pl.col("date") < day), pipe)
    for a, b in zip(pointers(full, rows).iter_rows(named=True), pointers(past, rows).iter_rows(named=True)):
        assert full[a["seq_start"]:a["seq_end"]].equals(past[b["seq_start"]:b["seq_end"]])


@pytest.mark.parametrize("column, delta", [("seq_end", 1), ("seq_end", -1), ("seq_end_rt", 1), ("seq_start", -1)])
def test_check_cutoff_catches_a_shifted_pointer(pipe, std, column, delta):
    events = event_table(std, pipe)
    rows = std.filter((pl.col("date") == date(2022, 5, 3)) & (pl.col("user_id") > 0))
    ptr = pointers(events, rows)
    check_cutoff(events, ptr, rows)
    with pytest.raises(DataContractViolation, match="序列"):
        check_cutoff(events, ptr.with_columns(pl.col(column) + delta), rows)


def test_main_fingerprint_unchanged(built):
    before = fingerprint(feature_dir(built))
    build_sequence_data(built)
    assert fingerprint(feature_dir(built)) == before
    assert set(SPLIT_FILTERS) == {"train", "valid", "test_biased", "test_random"}


def test_rebuild_is_identical(built):
    build_sequence_data(built)
    first = seq_build_id(built)
    build_sequence_data(built)
    assert seq_build_id(built) == first


def test_stale_manifest_is_rejected(built):
    with pytest.raises(DataContractViolation, match="10_sequence_data"):
        load_events(built)
    build_sequence_data(built)
    write_manifest(built, "other")
    with pytest.raises(DataContractViolation, match="10_sequence_data"):
        load_pointers(built, "train")


def test_changed_log_is_rejected(built):
    from pathlib import Path
    f = Path(built.work_dir) / "interim" / "log.parquet"
    log = pl.read_parquet(f)
    log.with_columns(long_view=1 - pl.col("long_view")).write_parquet(f)
    with pytest.raises(DataContractViolation, match="03_features"):
        build_sequence_data(built)


def test_light_pipeline_is_enough(built, std):
    light = FeaturePipeline.load(feature_dir(built) / "pipeline", tables=False)
    assert np.all(np.diff(event_table(std, light)["user_id"].to_numpy()) >= 0)
