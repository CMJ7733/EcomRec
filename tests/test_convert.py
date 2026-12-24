from __future__ import annotations

import polars as pl

from feedrec.data import schema
from feedrec.data.convert import convert_raw


def test_convert_cleans(raw_dir, tmp_path):
    stats = convert_raw(raw_dir, tmp_path)
    log = pl.read_parquet(tmp_path / "log.parquet")
    videos = pl.read_parquet(tmp_path / "videos.parquet")
    users = pl.read_parquet(tmp_path / "users.parquet")
    assert stats == {"duplicates": 5, "bad_duration": 3}
    assert log["play_time_ms"].min() >= 0 and log["duration_ms"].min() > 0
    assert log.schema["date"] == pl.Date
    assert log["hour"].is_between(0, 23).all()
    assert log["time_ms"].is_sorted()
    assert set(log["is_rand"]) == {0, 1}
    assert not schema.FORBIDDEN_COLUMNS & (set(log.columns) | set(videos.columns) | set(users.columns))


def test_missing_and_unknown_category_map_to_zero(interim_dir):
    videos = pl.read_parquet(interim_dir / "videos.parquet")
    assert videos.height == 300  # 缺类目的视频保留
    assert videos["cat1"].null_count() == 0 and videos["cat2"].null_count() == 0
    assert videos.filter(pl.col("cat1") == 0).height == 5
    assert videos.filter(pl.col("cat2") == 0).height > 5  # 含 -124


def test_negative_play_time_is_clipped(raw_dir, tmp_path):
    import shutil

    raw = tmp_path / "raw"
    shutil.copytree(raw_dir, raw)
    path = raw / "KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv"
    df = pl.read_csv(path)
    df.with_columns(play_time_ms=pl.when(pl.int_range(pl.len()) == 0).then(-5)
                    .otherwise("play_time_ms")).write_csv(path)
    convert_raw(raw, tmp_path / "out")
    assert pl.read_parquet(tmp_path / "out/log.parquet")["play_time_ms"].min() == 0
