"""全库召回的真实长播、视频库与过滤条件。不导入 torch"""
from __future__ import annotations

from datetime import date

import polars as pl


def _prior_exposures(log: pl.DataFrame, rows: pl.DataFrame) -> pl.Series:
    """rows 含 video_id 与 date：该视频在 date 之前的普通曝光次数"""
    daily = log.filter(pl.col("is_rand") == 0).group_by("video_id", "date").len("n").sort("date")
    # 某天的累计次数从次日起可见
    total = daily.select("video_id", pl.col("date").dt.offset_by("1d"),
                         total=pl.col("n").cum_sum().over("video_id").cast(pl.Int64)).sort("date")
    out = rows.with_row_index("_i").sort("date").join_asof(total, on="date", by="video_id", strategy="backward",
                                                               check_sortedness=False)  # 两边都已按 date 排序
    return out.sort("_i")["total"].fill_null(0).rename("n_prior")


def new_long_views(log: pl.DataFrame, lo: date, hi: date) -> pl.DataFrame:
    """真实长播：[lo, hi] 内普通流量的长播，且该用户在当天之前从未见过该视频（含随机曝光），按天去重。

    输出 user_id, date, video_id, n_prior；n_prior 为当天之前该视频的普通曝光次数。
    """
    keys = ["user_id", "video_id"]
    hits = log.filter(
        pl.col("date").is_between(lo, hi) & (pl.col("is_rand") == 0) & (pl.col("long_view") == 1)
    ).select("user_id", "date", "video_id").unique()
    first = log.join(hits.select(keys).unique(), on=keys, how="semi").group_by(keys).agg(first=pl.col("date").min())
    out = hits.join(first, on=keys).filter(pl.col("first") == pl.col("date")).drop("first").sort(
        "user_id", "date", "video_id")
    return out.with_columns(_prior_exposures(log, out))
