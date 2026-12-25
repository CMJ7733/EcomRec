"""按天滚动统计：使用日期 d 的特征只看 [d-w, d-1]，绝不含当天"""
from __future__ import annotations

import polars as pl

_MIN_STRENGTH, _MAX_STRENGTH = 1.0, 1000.0


def estimate_prior(log: pl.DataFrame, keys: list[str], target: str) -> tuple[float, float]:
    """Beta-Binomial 矩估计，返回（均值，强度）。

    实体间差异越大，强度越小，平滑越弱。只应传入训练期数据。
    """
    g = log.filter(pl.col(target).is_not_null()).group_by(keys).agg(
        n=pl.len(), k=pl.col(target).sum()).sort(keys)  # 分组顺序不固定，会改变浮点求和的末位
    total, m = g["n"].sum(), g.height
    if total == 0:
        return 0.0, _MAX_STRENGTH
    mean = g["k"].sum() / total
    if m < 2 or mean in (0.0, 1.0) or total == m:
        return mean, _MAX_STRENGTH
    # 组内相关系数 ρ 的方差分析估计；强度 = 1/ρ - 1
    n, p = g["n"], g["k"] / g["n"]
    msb = (n * (p - mean) ** 2).sum() / (m - 1)
    msw = (n * p * (1 - p)).sum() / (total - m)
    n0 = (total - (n**2).sum() / total) / (m - 1)
    denom = msb + (n0 - 1) * msw
    rho = (msb - msw) / denom if denom > 0 else 0.0
    if rho <= 0:
        return mean, _MAX_STRENGTH
    return mean, min(max(1 / rho - 1, _MIN_STRENGTH), _MAX_STRENGTH)


def _percentile_rank(col: str) -> pl.Expr:
    """当日有曝光的实体间的分位 (0, 1]；窗口内零曝光记 0，与未出现过的实体一致"""
    imp = pl.when(pl.col(col) > 0).then(pl.col(col))
    return (imp.rank("max").over("date") / imp.count().over("date")).fill_null(0.0)


def rolling_table(
    log: pl.DataFrame,
    keys: list[str],
    targets: list[str],
    windows: list[int],
    priors: dict[str, tuple[float, float]],
    prefix: str,
) -> pl.DataFrame:
    """输出 keys + date（使用日期）+ {prefix}_{target}_{w}d + {prefix}_imp_rank_{w}d"""
    daily = log.group_by(*keys, "date").agg(
        pl.len().alias("imp"),
        *[pl.col(t).sum().alias(f"{t}_pos") for t in targets],
        *[pl.col(t).count().alias(f"{t}_n") for t in targets],  # count 不计空值
    )
    # 某天的计数对之后 1..max(w) 天可见
    shifted = pl.concat([
        daily.with_columns(pl.col("date").dt.offset_by(f"{lag}d"), lag=pl.lit(lag))
        for lag in range(1, max(windows) + 1)
    ])
    counts = ["imp"] + [f"{t}_{s}" for t in targets for s in ("pos", "n")]
    out = shifted.group_by(*keys, "date").agg(
        pl.col(c).filter(pl.col("lag") <= w).sum().alias(f"{c}_{w}") for w in windows for c in counts
    )
    return out.select(
        *keys, "date",
        *[((pl.col(f"{t}_pos_{w}") + priors[t][0] * priors[t][1])
           / (pl.col(f"{t}_n_{w}") + priors[t][1])).alias(f"{prefix}_{t}_{w}d")
          for w in windows for t in targets],
        *[_percentile_rank(f"imp_{w}").alias(f"{prefix}_imp_rank_{w}d") for w in windows],
    )
