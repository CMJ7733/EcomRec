from __future__ import annotations

import shutil
from datetime import date

import polars as pl
import pytest

from feedrec.data import schema
from feedrec.data.convert import convert_raw
from feedrec.data.synthetic import make_synthetic


def test_convert_cleans(raw_dir, tmp_path):
    stats = convert_raw(raw_dir, tmp_path)
    log = pl.read_parquet(tmp_path / "log.parquet")
    videos = pl.read_parquet(tmp_path / "videos.parquet")
    users = pl.read_parquet(tmp_path / "users.parquet")
    assert stats == {"duplicates": 5, "missing": 0, "date_mismatch": 0, "bad_duration": 3}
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


def _edit(raw_dir, tmp_path, name, n, **values):
    """复制原始数据，把某个文件前 n 行的若干列改成给定字面量"""
    raw = tmp_path / "raw"
    shutil.copytree(raw_dir, raw)
    path = next(raw.rglob(name))
    first = pl.int_range(pl.len()) < n
    pl.read_csv(path, infer_schema=False).with_columns(
        pl.when(first).then(pl.lit(v)).otherwise(pl.col(c)).alias(c) for c, v in values.items()
    ).write_csv(path)
    return raw


def test_date_and_hour_follow_impression_time(raw_dir, tmp_path):
    """官方 date / hourmin 记录时间略晚于曝光，零点前后会差一天；以 time_ms 为准并保留该行"""
    raw = _edit(raw_dir, tmp_path, "log_random*", 1, date="20220423", hourmin="0")
    first = pl.read_csv(next(raw.rglob("log_random*")))[0]
    convert_raw(raw, tmp_path / "out")
    row = pl.read_parquet(tmp_path / "out/log.parquet").filter(
        (pl.col("time_ms") == first["time_ms"][0]) & (pl.col("user_id") == first["user_id"][0]))
    cst = pl.Series([first["time_ms"][0] + 8 * 3_600_000]).cast(pl.Datetime("ms"))
    assert row["date"][0] == cst.dt.date()[0] == date(2022, 4, 22)
    assert row["hour"][0] == cst.dt.hour()[0]


def test_row_with_unrelated_date_is_dropped(raw_dir, tmp_path):
    raw = _edit(raw_dir, tmp_path, "log_random*", 1, date="20220507")
    assert convert_raw(raw, tmp_path / "out")["date_mismatch"] == 1


def test_systematic_date_mismatch_fails_with_examples(raw_dir, tmp_path):
    raw = _edit(raw_dir, tmp_path, "log_random*", 3000, date="20220507")
    with pytest.raises(ValueError, match="date_mismatch"):
        convert_raw(raw, tmp_path / "out")


def test_float_blank_and_nan_text(raw_dir, tmp_path):
    raw = _edit(raw_dir, tmp_path, "log_random*", 2, duration_ms="17200.0", tab="")
    pl.read_csv(next(raw.rglob("user_features*")), infer_schema=False).with_columns(
        onehot_feat1=pl.lit("nan")).write_csv(next(raw.rglob("user_features*")))
    assert convert_raw(raw, tmp_path / "out")["missing"] == 2
    assert pl.read_parquet(tmp_path / "out/users.parquet")["onehot_feat1"].null_count() == 200


def test_negative_play_time_is_clipped(raw_dir, tmp_path):
    raw = _edit(raw_dir, tmp_path, "log_random*", 1, play_time_ms="-5")
    convert_raw(raw, tmp_path / "out")
    assert pl.read_parquet(tmp_path / "out/log.parquet")["play_time_ms"].min() == 0


def test_output_does_not_depend_on_raw_row_order(raw_dir, tmp_path):
    """时间、用户、视频都相同但标签不同的行也要有固定顺序，否则重建特征会让已有模型失效"""
    raw = tmp_path / "raw"
    shutil.copytree(raw_dir, raw)
    path = next(raw.rglob("log_random*"))
    df = pl.read_csv(path, infer_schema=False)
    flip = pl.when(pl.col("is_like") == "1").then(pl.lit("0")).otherwise(pl.lit("1"))
    df = pl.concat([df, df.head(200).with_columns(is_like=flip)])
    out = []
    for i, frame in enumerate((df, df.reverse())):
        frame.write_csv(path)
        convert_raw(raw, tmp_path / str(i))
        out.append((tmp_path / str(i) / "log.parquet").read_bytes())
    assert out[0] == out[1]


def test_reads_the_named_dataset(tmp_path):
    make_synthetic(tmp_path / "raw", dataset="KuaiRand-1K")
    assert (tmp_path / "raw/KuaiRand-1K/data/log_random_4_22_to_5_08_1k.csv").exists()
    convert_raw(tmp_path / "raw", tmp_path / "out", "KuaiRand-1K")
    assert (tmp_path / "out/log.parquet").exists()


def test_video_duration_is_kept(interim_dir):
    videos = pl.read_parquet(interim_dir / "videos.parquet").select("video_id", "video_duration_ms")
    log = pl.read_parquet(interim_dir / "log.parquet").select("video_id", "duration_ms").unique()
    joined = log.join(videos, on="video_id")
    assert joined.height == log.height and joined["duration_ms"].equals(joined["video_duration_ms"], check_names=False)


def test_captions_survive_newlines_and_missing_rows(interim_dir):
    c = pl.read_parquet(interim_dir / "captions.parquet")
    assert c.columns == ["video_id", "text"]
    assert c["text"].null_count() == 0 and c["video_id"].is_unique().all()
    assert set(range(300)) - set(c["video_id"]) == set(range(5))  # 前 5 个视频没有文案行
    text = dict(c.iter_rows())
    assert text[7] == ""  # 文案与封面文字都为空
    assert text[8] == '第一行\n第二行,带逗号和"引号" 😀 封面8'


def test_captions_are_optional(raw_dir, tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(raw_dir, raw)
    (raw / "kuairand_video_captions.csv").unlink()
    convert_raw(raw, tmp_path / "out")
    assert not (tmp_path / "out/captions.parquet").exists()
