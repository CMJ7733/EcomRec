"""全库召回指标。每个（用户，天）为一次查询。

各查询的指标存成与 user_day_auc 相同的表（user_id, date, auc, n），auc 为指标值、n 恒为 1，
因此可以直接使用 bootstrap_gauc、bootstrap_diff 与 seed_diffs。
"""
from __future__ import annotations

import polars as pl

_QUERY = ["user_id", "date"]


def hit_table(recs: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """truth 加上推荐名次 rank（从 1 开始），未命中为空"""
    return truth.join(recs.select(*_QUERY, "item", "rank"), on=[*_QUERY, "item"], how="left", maintain_order="left")


def _per_query(hits: pl.DataFrame, value: pl.Expr) -> pl.DataFrame:
    return hits.group_by(_QUERY).agg(auc=value.cast(pl.Float64), n=pl.lit(1, dtype=pl.Int64)).sort(_QUERY)


def recall_table(hits: pl.DataFrame, k: int) -> pl.DataFrame:
    return _per_query(hits, (pl.col("rank") <= k).fill_null(False).mean())


def ndcg_table(hits: pl.DataFrame, k: int) -> pl.DataFrame:
    """理想情况为前 min(真实数, k) 位全部命中"""
    dcg = (1 / (pl.col("rank") + 1).log(2)).filter(pl.col("rank") <= k).sum()
    ideal = (1 / (pl.int_range(pl.len()) + 2).log(2)).head(k).sum()
    return _per_query(hits, dcg / ideal)


def coverage(recs: pl.DataFrame, n_items: int, k: int) -> float:
    """推荐过的不同视频占视频库的比例"""
    return recs.filter(pl.col("rank") <= k)["item"].n_unique() / n_items


def recall_ceiling(truth: pl.DataFrame, k: int) -> float:
    """一天的真实长播可能多于 k 个，此时 Recall@k 到不了 1"""
    n = truth.group_by(_QUERY).len("n")["n"]
    return float((n.clip(upper_bound=k) / n).mean())


def summarize(recs: pl.DataFrame, truth: pl.DataFrame, n_items: int, ks: list[int]) -> dict[str, float]:
    """写入 result.json 与 MLflow 的汇总指标（MLflow 的指标名不允许 @）。NDCG 用最小的 k，覆盖率用最大的 k"""
    hits, lo, hi = hit_table(recs, truth), min(ks), max(ks)
    return {**{f"recall_{k}": float(recall_table(hits, k)["auc"].mean()) for k in ks},
            f"ndcg_{lo}": float(ndcg_table(hits, lo)["auc"].mean()), f"coverage_{hi}": coverage(recs, n_items, hi)}
