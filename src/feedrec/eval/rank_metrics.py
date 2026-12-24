"""排序指标：AUC、LogLoss、GAUC"""
from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score


def compute_auc(y: np.ndarray, s: np.ndarray) -> float:
    """全局 AUC；只有单一类别时无定义，返回 nan"""
    return float(roc_auc_score(y, s)) if np.unique(y).size == 2 else float("nan")


def compute_logloss(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))


def user_day_auc(y: np.ndarray, s: np.ndarray, user_ids: np.ndarray, dates: np.ndarray) -> pl.DataFrame:
    """每个（用户，天）的 AUC（同分取平均名次），只含同时有正负样本的组。

    必须按天分组：用户历史特征每天变化，跨天比较时，前几天的正样本会抬高后几天的特征，
    即使标签毫无规律也会产生系统性的反向相关，使含用户特征的模型被严重低估。
    user_ids 必须是原始用户编号：用词表编号会把所有未知用户并成一个。
    """
    df = pl.DataFrame({"user_id": user_ids, "date": dates, "y": np.asarray(y, dtype=np.int64), "s": s})
    keys = ["user_id", "date"]
    pos, n = pl.col("pos"), pl.col("n")
    return (
        df.with_columns(rank=pl.col("s").rank("average").over(keys))
        .group_by(keys).agg(
            n=pl.len().cast(pl.Int64), pos=pl.col("y").sum(),
            rank_sum=pl.col("rank").filter(pl.col("y") == 1).sum())
        .filter((pos > 0) & (pos < n))
        .select(*keys, auc=(pl.col("rank_sum") - pos * (pos + 1) / 2) / (pos * (n - pos)), n="n")
        .sort(keys)
    )


def gauc(table: pl.DataFrame, weight: Literal["imp", "group"] = "imp") -> float:
    """按曝光数加权或各组等权；没有有效组时返回 nan"""
    if table.height == 0:
        return float("nan")
    w = table["n"].to_numpy() if weight == "imp" else None
    return float(np.average(table["auc"].to_numpy(), weights=w))


def selection_score(y: np.ndarray, s: np.ndarray, user_ids: np.ndarray, dates: np.ndarray) -> float:
    """早停指标：GAUC；没有有效组时退回全局 AUC，再不行记 0"""
    for score in (gauc(user_day_auc(y, s, user_ids, dates)), compute_auc(y, s)):
        if not np.isnan(score):
            return score
    return 0.0


def valid_user_ratio(y: np.ndarray, user_ids: np.ndarray, dates: np.ndarray) -> float:
    """至少有一天同时含正负样本的用户占比，即 GAUC 实际覆盖的用户"""
    valid = user_day_auc(y, np.zeros(len(y)), user_ids, dates)["user_id"].n_unique()
    return valid / np.unique(user_ids).size
