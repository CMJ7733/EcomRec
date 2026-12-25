"""多目标融合：各目标概率的加权幂乘，秒滑为惩罚项。权重只在验证集上搜索"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np
import polars as pl

from feedrec.eval.rank_metrics import gauc, user_day_auc

ROUTES = ("is_click", "long_view", "is_like", "is_skip")
# 点赞的验证 GAUC 噪声过大，只报告，不参与搜索
_COMPOSITE = ("is_click", "long_view", "not_skip")
_EPS = 1e-6

Weights = tuple[float, ...]


def fuse(probs: dict[str, np.ndarray], weights: Weights) -> np.ndarray:
    """返回对数分 Σ w·log p，秒滑用 1-p；与幂乘同序"""
    score = np.zeros(len(probs[ROUTES[0]]))
    for route, w in zip(ROUTES, weights):
        p = np.clip(probs[route], _EPS, 1 - _EPS)
        score += w * np.log(1 - p if route == "is_skip" else p)
    return score


def single_route(route: str) -> Weights:
    """只用一路的权重"""
    return tuple(float(r == route) for r in ROUTES)


def route_probs(pred: pl.DataFrame) -> dict[str, np.ndarray]:
    return {r: pred[f"p_{r}"].to_numpy() for r in ROUTES}


def route_tables(score: np.ndarray, pred: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """同一个分数对各目标的 user_day_auc 表；not_skip 为秒滑标签取反，去掉无定义的样本"""
    df = pred.select("user_id", "date", "is_click", "long_view", "is_like", not_skip=1 - pl.col("is_skip"), s=score)
    out = {}
    for t in ("is_click", "long_view", "is_like", "not_skip"):
        rows = df.filter(pl.col(t).is_not_null())
        out[t] = user_day_auc(*(rows[c].to_numpy() for c in (t, "s", "user_id", "date")))
    return out


def route_gaucs(score: np.ndarray, pred: pl.DataFrame) -> dict[str, float]:
    return {t: gauc(table) for t, table in route_tables(score, pred).items()}


def composite(gaucs: dict[str, float]) -> float:
    return float(np.mean([gaucs[t] for t in _COMPOSITE]))


def candidate_weights(grid: Sequence[float]) -> list[Weights]:
    """去掉全 0 与只差倍数的组合（倍数不改变排序）"""
    seen: dict[Weights, Weights] = {}
    for w in product(grid, repeat=len(ROUTES)):
        if any(w):
            seen.setdefault(tuple(x / max(w) for x in w), w)
    return list(seen.values())


def search_weights(preds: list[pl.DataFrame], grid: Sequence[float]) -> tuple[Weights, str]:
    """preds 为各种子校准后的验证集预测。返回（种子平均分最高的权重，最佳单路）"""
    probs = [route_probs(p) for p in preds]

    def score(w: Weights) -> float:
        return float(np.mean([composite(route_gaucs(fuse(q, w), p)) for q, p in zip(probs, preds)]))

    return max(candidate_weights(grid), key=score), max(ROUTES, key=lambda r: score(single_route(r)))
