"""全局时间切分"""
from __future__ import annotations

from datetime import date

import polars as pl
from omegaconf import DictConfig

SPLITS = ("warmup", "train", "valid", "test")


def split_bounds(cfg: DictConfig, name: str) -> tuple[date, date]:
    lo, hi = cfg.split[name]
    return date.fromisoformat(lo), date.fromisoformat(hi)


def assign_split(log: pl.DataFrame, cfg: DictConfig) -> pl.DataFrame:
    """按日期打上切分标签；不属于任何切分的日期被丢弃"""
    expr = pl.lit(None, dtype=pl.Utf8)
    for name in SPLITS:
        expr = pl.when(pl.col("date").is_between(*split_bounds(cfg, name))).then(pl.lit(name)).otherwise(expr)
    return log.with_columns(split=expr).filter(pl.col("split").is_not_null())
