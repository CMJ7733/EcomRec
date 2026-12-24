"""界面类型识别与秒滑标签"""
from __future__ import annotations

import polars as pl


def _valid_play() -> pl.Expr:
    """官方有效播放定义"""
    play, dur = pl.col("play_time_ms"), pl.col("duration_ms")
    return pl.when(dur <= 7000).then(play >= dur).otherwise(play > 7000)


def click_rule_agreement(log: pl.DataFrame) -> pl.DataFrame:
    """每个 tab 的点击与有效播放互为条件的概率。

    不用总体一致率：点击率低的双列 tab 大多数行都是"未点击、未播放"，总体上也会显得一致。
    """
    click = pl.col("is_click") == 1
    return log.group_by("tab").agg(
        n=pl.len(),
        p_valid_given_click=_valid_play().filter(click).mean(),
        p_click_given_valid=click.filter(_valid_play()).mean(),
    ).sort("tab")


def detect_single_column_tabs(
    log: pl.DataFrame, min_rows: int = 1000, threshold: float = 0.99
) -> list[int]:
    """单列界面的 is_click 就是有效播放，两个条件概率都应接近 1"""
    return click_rule_agreement(log).filter(
        (pl.col("n") >= min_rows)
        & (pl.col("p_valid_given_click") >= threshold)
        & (pl.col("p_click_given_valid") >= threshold)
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
