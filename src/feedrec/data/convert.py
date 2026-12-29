"""原始 CSV → 清洗后的 Parquet"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from feedrec.data import schema
from feedrec.utils.io import write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)


# 缺任何一列都无法使用的字段
_REQUIRED = ("user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like", "is_hate",
             "long_view", "play_time_ms", "duration_ms", "is_rand", "tab")
_MAX_BAD_RATIO = 0.01


def _to_int(col: str) -> pl.Expr:
    """整数列在 CSV 中可能带小数点、为空或写作 nan"""
    return pl.col(col).cast(pl.Float64, strict=False).fill_nan(None).cast(pl.Int64)


def _load_log(data_dir: Path) -> tuple[pl.DataFrame, dict[str, int]]:
    files = sorted(data_dir.glob("log_*.csv"))
    if not files:
        raise FileNotFoundError(f"{data_dir} 下没有日志文件，请先运行 scripts/00_download.py")
    df = pl.concat([
        pl.read_csv(f, columns=list(schema.LOG_COLUMNS), infer_schema=False).select(
            _to_int(c) for c in schema.LOG_COLUMNS
        ) for f in files
    ])
    stats, total = {}, df.height

    def keep(name: str, frame: pl.DataFrame, cond: pl.Expr) -> pl.DataFrame:
        kept = frame.filter(cond)
        stats[name] = frame.height - kept.height
        if name in ("missing", "date_mismatch") and stats[name] > _MAX_BAD_RATIO * total:
            examples = frame.filter(~cond).head(5).select("date", "hourmin", "time_ms").to_dicts()
            raise ValueError(f"{name} 有 {stats[name]:,} / {total:,} 行，说明对数据格式的假设有误，示例：{examples}")
        return kept

    unique = df.unique()
    stats["duplicates"] = df.height - unique.height
    df = keep("missing", unique, pl.all_horizontal(pl.col(_REQUIRED).is_not_null()))
    # 官方 date / hourmin 比曝光时刻略晚，零点前后会差一天，因此日期和小时一律由 time_ms（北京时间）得出
    cst = pl.from_epoch(pl.col("time_ms") + 8 * 3_600_000, time_unit="ms")
    df = df.with_columns(day=cst.dt.date(), hour=cst.dt.hour().cast(pl.Int64))
    gap = (pl.col("date").cast(pl.Utf8).str.to_date("%Y%m%d") - pl.col("day")).dt.total_days()
    df = keep("date_mismatch", df, gap.is_between(0, 1))
    # Pure 中时长为 0 的全部是图文作品，没有时长可言
    df = keep("bad_duration", df, pl.col("duration_ms") > 0)
    return df.with_columns(
        date=pl.col("day"),
        play_time_ms=pl.col("play_time_ms").clip(lower_bound=0),
    ).drop("hourmin", "day").sort("time_ms", "user_id", "video_id", pl.all()), stats  # 前三列可能并列，用其余列定序


def _load_videos(raw_dir: Path, data_dir: Path) -> pl.DataFrame:
    basic = next(data_dir.glob("video_features_basic_*.csv"))
    videos = pl.read_csv(
        basic, infer_schema=False,
        columns=["video_id", "author_id", "video_type", "upload_dt", "upload_type", "music_type", "tag",
                 "video_duration"],
    ).select(
        _to_int("video_id"), _to_int("author_id"), "video_type", "upload_type",
        _to_int("music_type"),
        upload_dt=pl.col("upload_dt").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False),
        video_duration_ms=_to_int("video_duration"),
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


def _load_captions(path: Path, videos: pl.DataFrame) -> pl.DataFrame:
    """文案与封面文字合为一列；表中没有的视频不补行"""
    text = pl.concat_str(pl.col("caption", "show_cover_text").fill_null(""), separator=" ").str.strip_chars()
    return pl.scan_csv(path, infer_schema=False).select(
        _to_int("final_video_id").alias("video_id"), text=text,
    ).join(videos.lazy().select("video_id"), on="video_id", how="semi").collect(
        engine="streaming").unique("video_id", keep="first", maintain_order=True).sort("video_id")


def convert_raw(raw_dir: Path, interim_dir: Path, dataset: str = "KuaiRand-Pure") -> dict[str, int]:
    raw_dir, interim_dir = Path(raw_dir), Path(interim_dir)
    data_dir = raw_dir / dataset / "data"
    logs, stats = _load_log(data_dir)
    users = pl.read_csv(
        next(data_dir.glob("user_features_*.csv")), infer_schema=False,
        columns=list(schema.USER_COLUMNS),
    ).select(_to_int(c) for c in schema.USER_COLUMNS).unique("user_id", keep="first", maintain_order=True)
    write_parquet(logs, interim_dir / "log.parquet")
    write_parquet(users, interim_dir / "users.parquet")
    videos = _load_videos(raw_dir, data_dir)
    write_parquet(videos, interim_dir / "videos.parquet")
    captions = raw_dir / "kuairand_video_captions.csv"
    if captions.exists():
        write_parquet(_load_captions(captions, videos), interim_dir / "captions.parquet")
    log.info(f"转换完成：{logs.height:,} 条曝光；清洗计数 {stats}")
    return stats
