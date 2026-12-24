"""原始 CSV → 清洗后的 Parquet"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from feedrec.data import schema
from feedrec.utils.io import write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)


def _to_int(col: str) -> pl.Expr:
    """部分整数列在 CSV 中带小数点或为空"""
    return pl.col(col).cast(pl.Float64, strict=False).cast(pl.Int64)


def _load_log(data_dir: Path) -> tuple[pl.DataFrame, dict[str, int]]:
    files = sorted(data_dir.glob("log_*.csv"))
    if not files:
        raise FileNotFoundError(f"{data_dir} 下没有日志文件，请先运行 scripts/00_download.py")
    df = pl.concat([
        pl.read_csv(f, columns=list(schema.LOG_COLUMNS)).select(
            pl.col(schema.LOG_COLUMNS).cast(pl.Int64)
        ) for f in files
    ])
    unique = df.unique()
    clean = unique.filter(pl.col("duration_ms") > 0)
    stats = {"duplicates": df.height - unique.height, "bad_duration": unique.height - clean.height}
    clean = clean.with_columns(
        date=pl.col("date").cast(pl.Utf8).str.to_date("%Y%m%d"),
        hour=pl.col("hourmin") // 100,
        play_time_ms=pl.col("play_time_ms").clip(lower_bound=0),
    ).drop("hourmin").sort("time_ms", "user_id", "video_id")
    return clean, stats


def _load_videos(raw_dir: Path, data_dir: Path) -> pl.DataFrame:
    basic = next(data_dir.glob("video_features_basic_*.csv"))
    videos = pl.read_csv(
        basic, infer_schema=False,
        columns=["video_id", "author_id", "video_type", "upload_dt", "upload_type", "music_type", "tag"],
    ).select(
        _to_int("video_id"), _to_int("author_id"), "video_type", "upload_type",
        _to_int("music_type"),
        upload_dt=pl.col("upload_dt").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False),
        first_tag=pl.col("tag").str.split(",").list.first().cast(pl.Int64, strict=False),
    ).unique("video_id", keep="first", maintain_order=True)

    # 类目表覆盖全库，先按出现过的视频过滤再加载
    cats = pl.scan_csv(raw_dir / "kuairand_video_categories.csv", infer_schema=False).select(
        _to_int("final_video_id").alias("video_id"),
        _to_int("first_level_category_id").alias("cat1"),
        _to_int("second_level_category_id").alias("cat2"),
    ).join(videos.lazy().select("video_id"), on="video_id", how="semi").collect(engine="streaming")
    cats = cats.unique("video_id", keep="first", maintain_order=True)
    # 缺失或 -124 统一为 0
    return videos.join(cats, on="video_id", how="left", maintain_order="left").with_columns(
        pl.col("cat1", "cat2").clip(lower_bound=0).fill_null(0)
    )


def convert_raw(raw_dir: Path, interim_dir: Path) -> dict[str, int]:
    raw_dir, interim_dir = Path(raw_dir), Path(interim_dir)
    data_dir = raw_dir / "KuaiRand-Pure" / "data"
    logs, stats = _load_log(data_dir)
    users = pl.read_csv(
        next(data_dir.glob("user_features_*.csv")), infer_schema=False,
        columns=list(schema.USER_COLUMNS),
    ).select(_to_int(c) for c in schema.USER_COLUMNS).unique("user_id", keep="first", maintain_order=True)
    write_parquet(logs, interim_dir / "log.parquet")
    write_parquet(users, interim_dir / "users.parquet")
    write_parquet(_load_videos(raw_dir, data_dir), interim_dir / "videos.parquet")
    log.info(f"转换完成：{logs.height:,} 条曝光；去重 {stats['duplicates']}，时长异常 {stats['bad_duration']}")
    return stats
