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


def per_user_auc(y: np.ndarray, s: np.ndarray, user_ids: np.ndarray) -> pl.DataFrame:
    """每个用户的 AUC（同分取平均名次），只含同时有正负样本的用户，按 user_id 排序。

    user_ids 必须是原始用户编号：用词表编号会把所有未知用户并成一个。
    """
    df = pl.DataFrame({"user_id": user_ids, "y": np.asarray(y, dtype=np.int64), "s": s})
    return (
        df.with_columns(rank=pl.col("s").rank("average").over("user_id"))
        .group_by("user_id").agg(
            n=pl.len().cast(pl.Int64), pos=pl.col("y").sum(),
            rank_sum=pl.col("rank").filter(pl.col("y") == 1).sum())
        .filter((pl.col("pos") > 0) & (pl.col("pos") < pl.col("n")))
        .select("user_id", auc=(pl.col("rank_sum") - pl.col("pos") * (pl.col("pos") + 1) / 2)
                / (pl.col("pos") * (pl.col("n") - pl.col("pos"))), n="n")
        .sort("user_id")
    )


def gauc(table: pl.DataFrame, weight: Literal["imp", "user"] = "imp") -> float:
    """按曝光数加权或用户等权；没有有效用户时返回 nan"""
    if table.height == 0:
        return float("nan")
    w = table["n"].to_numpy() if weight == "imp" else None
    return float(np.average(table["auc"].to_numpy(), weights=w))


def valid_user_ratio(y: np.ndarray, user_ids: np.ndarray) -> float:
    """同时有正负样本的用户占比"""
    m = pl.DataFrame({"u": user_ids, "y": y}).group_by("u").agg(pl.col("y").mean())["y"]
    return float(((m > 0) & (m < 1)).mean())
