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


def _stack(tables: list[pl.DataFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """多个种子的用户表 → (用户, 种子平均后的 AUC, 曝光数)。

    同一切分上各种子的用户与曝光数相同，因此先平均用户 AUC 再加权，等于先算 GAUC 再平均。
    """
    tables = [t.sort("user_id") for t in tables]
    users = tables[0]["user_id"].to_numpy()
    if any(not np.array_equal(t["user_id"].to_numpy(), users) for t in tables):
        raise ValueError("各种子的有效用户集合不一致")
    return users, np.mean([t["auc"].to_numpy() for t in tables], axis=0), tables[0]["n"].to_numpy()


def _bootstrap(values: np.ndarray, n: np.ndarray, n_boot: int, seed: int) -> CI:
    if values.size == 0:
        return CI(float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = values.size
    stats = []
    for start in range(0, n_boot, _CHUNK):  # 分块，避免一次生成过大的权重矩阵
        w = rng.multinomial(m, np.full(m, 1 / m), size=min(_CHUNK, n_boot - start)) * n
        stats.append(w @ values / w.sum(axis=1))
    lo, hi = np.percentile(np.concatenate(stats), [2.5, 97.5])
    return CI(float(np.average(values, weights=n)), float(lo), float(hi))


def bootstrap_gauc(tables: list[pl.DataFrame], n_boot: int, seed: int = 42) -> CI:
    """tables 为每个种子一张 per_user_auc 表"""
    _, auc, n = _stack(tables)
    return _bootstrap(auc, n, n_boot, seed)


def bootstrap_diff(a: list[pl.DataFrame], b: list[pl.DataFrame], n_boot: int, seed: int = 42) -> CI:
    """配对差值 a - b，两个模型使用同一组重采样用户"""
    users_a, auc_a, n = _stack(a)
    users_b, auc_b, _ = _stack(b)
    if not np.array_equal(users_a, users_b):
        raise ValueError("两个模型的有效用户集合不一致，无法配对比较")
    return _bootstrap(auc_a - auc_b, n, n_boot, seed)
