"""界面类型识别与秒滑标签"""
from __future__ import annotations

import polars as pl


def tab_profile(log: pl.DataFrame) -> pl.DataFrame:
    """每个 tab 未点击的曝光中有播放的比例。

    单列自动播放，未点击（未达到有效播放）的曝光也有播放时长；双列不点击就没有播放。
    不用"点击是否满足有效播放公式"判断：真实数据的单列 tab 中约 3% 的点击播放很短，界限不清。
    """
    return log.group_by("tab").agg(
        n=pl.len(), click_rate=pl.col("is_click").mean(),
        p_play_given_unclicked=(pl.col("play_time_ms") > 0).filter(pl.col("is_click") == 0).mean(),
    ).sort("tab")


def detect_single_column_tabs(
    log: pl.DataFrame, min_rows: int = 1000, threshold: float = 0.8
) -> list[int]:
    return tab_profile(log).filter(
        (pl.col("n") >= min_rows) & (pl.col("p_play_given_unclicked") >= threshold)
    )["tab"].to_list()


def add_labels(log: pl.DataFrame, single_tabs: list[int]) -> pl.DataFrame:
    """新增 is_skip：只在真正播放过、且视频不短于 5 秒的样本上有定义，其余为空"""
    played = pl.col("tab").is_in(single_tabs) | (pl.col("is_click") == 1)
    defined = played & (pl.col("duration_ms") >= 5000)
    return log.with_columns(
        is_skip=pl.when(pl.col("is_hate") == 1).then(1)
        .when(defined).then((pl.col("play_time_ms") < 3000).cast(pl.Int64))
        .otherwise(None)
    )
