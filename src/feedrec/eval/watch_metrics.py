"""时长预测的指标：用户内 XAUC、首位视频时长"""
from __future__ import annotations

from collections.abc import Sequence

import polars as pl

_KEYS = ["user_id", "date"]


def user_day_xauc(
    y: Sequence[float], s: Sequence[float], user_ids: Sequence[int], dates: Sequence,
) -> pl.DataFrame:
    """每个（用户，天）内，真实时长不同的样本对中排序正确的比例，预测同分记 0.5。

    返回列与 user_day_auc 相同，可直接用于 gauc 与 bootstrap；没有可比样本对的组不输出。
    """
    df = pl.DataFrame({"user_id": user_ids, "date": dates, "y": y, "s": s})
    a, b = pl.col("s"), pl.col("s_b")
    pairs = df.join(df, on=_KEYS, suffix="_b").filter(pl.col("y") > pl.col("y_b"))
    auc = pairs.group_by(_KEYS).agg(auc=((a > b).cast(pl.Float64) + 0.5 * (a == b)).mean())
    n = df.group_by(_KEYS).agg(n=pl.len().cast(pl.Int64))
    return auc.join(n, on=_KEYS).select(*_KEYS, "auc", "n").sort(_KEYS)


def top1_duration(
    score: Sequence[float], duration_ms: Sequence[int], user_ids: Sequence[int], dates: Sequence,
) -> tuple[float, float]:
    """（得分最高视频的平均时长，组内平均时长），只含至少两条曝光的组，各组等权"""
    d, s = pl.col("d"), pl.col("s")
    t = (
        pl.DataFrame({"user_id": user_ids, "date": dates, "s": score, "d": duration_ms})
        .group_by(_KEYS).agg(n=pl.len(), top=d.filter(s == s.max()).mean(), avg=d.mean())
        .filter(pl.col("n") > 1).sort(_KEYS)
    )
    if t.height == 0:
        return float("nan"), float("nan")
    return t["top"].mean(), t["avg"].mean()
