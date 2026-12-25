"""按用户重采样的 95% 置信区间"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import polars as pl

_CHUNK = 50


class CI(NamedTuple):
    mean: float
    lo: float
    hi: float


def _stack(tables: list[pl.DataFrame]) -> pl.DataFrame:
    """多个种子的 user_day_auc 表 → 一张表，auc 为种子平均。

    同一切分上各种子的分组与曝光数相同，因此先平均 AUC 再加权，等于先算 GAUC 再平均。
    """
    tables = [t.sort("user_id", "date") for t in tables]
    keys = tables[0].select("user_id", "date")
    if any(not t.select("user_id", "date").equals(keys) for t in tables):
        raise ValueError("各种子的有效用户集合不一致")
    return tables[0].with_columns(auc=pl.Series(np.mean([t["auc"].to_numpy() for t in tables], axis=0)))


def _bootstrap(table: pl.DataFrame, n_boot: int, seed: int) -> CI:
    """对用户重采样：同一用户的多天不独立，必须整体抽取"""
    if table.height == 0:
        return CI(float("nan"), float("nan"), float("nan"))
    per_user = table.group_by("user_id", maintain_order=True).agg(
        num=(pl.col("auc") * pl.col("n")).sum(), den=pl.col("n").sum())
    num, den = per_user["num"].to_numpy(), per_user["den"].to_numpy()
    rng = np.random.default_rng(seed)
    m = num.size
    stats = []
    for start in range(0, n_boot, _CHUNK):  # 分块，避免一次生成过大的权重矩阵
        w = rng.multinomial(m, np.full(m, 1 / m), size=min(_CHUNK, n_boot - start))
        stats.append(w @ num / (w @ den))
    lo, hi = np.percentile(np.concatenate(stats), [2.5, 97.5])
    return CI(float(num.sum() / den.sum()), float(lo), float(hi))


def bootstrap_gauc(tables: list[pl.DataFrame], n_boot: int, seed: int = 42) -> CI:
    """tables 为每个种子一张 user_day_auc 表"""
    return _bootstrap(_stack(tables), n_boot, seed)


def bootstrap_diff(a: list[pl.DataFrame], b: list[pl.DataFrame], n_boot: int, seed: int = 42) -> CI:
    """配对差值 a - b，两个模型使用同一组重采样用户"""
    ta, tb = _stack(a), _stack(b)
    if not ta.select("user_id", "date").equals(tb.select("user_id", "date")):
        raise ValueError("两个模型的有效用户集合不一致，无法配对比较")
    return _bootstrap(ta.with_columns(auc=ta["auc"] - tb["auc"]), n_boot, seed)
