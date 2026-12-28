"""按用户重采样的 95% 置信区间"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import polars as pl

from feedrec.eval.rank_metrics import gauc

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


def seed_diffs(a: list[pl.DataFrame], b: list[pl.DataFrame]) -> list[float]:
    """逐个种子的差值 a - b。bootstrap 区间只反映用户抽样，训练随机性要看这里"""
    return [gauc(x) - gauc(y) for x, y in zip(a, b, strict=True)]


def same_sign(diffs: list[float]) -> bool:
    """全部严格大于 0，或全部严格小于 0"""
    return all(d > 0 for d in diffs) or all(d < 0 for d in diffs)


def bootstrap_composite_diff(
    a: dict[str, list[pl.DataFrame]], b: dict[str, list[pl.DataFrame]], n_boot: int, seed: int = 42,
) -> CI:
    """多个目标 GAUC 平均值的配对差值 a - b。a、b 为 {目标: 每个种子一张 user_day_auc 表}。

    对各目标有效用户的并集只抽一次权重，再分别算各目标的 GAUC 差值并平均。
    不能把各目标的表内连接：那会丢掉只对部分目标有效的组，均值与表中数字对不上。
    """
    per_target = []
    for target in a:
        ta, tb = _stack(a[target]), _stack(b[target])
        if not ta.select("user_id", "date").equals(tb.select("user_id", "date")):
            raise ValueError("两个模型的有效用户集合不一致，无法配对比较")
        per_target.append(ta.with_columns(auc=ta["auc"] - tb["auc"]).group_by("user_id").agg(
            num=(pl.col("auc") * pl.col("n")).sum(), den=pl.col("n").sum()))
    users = np.unique(np.concatenate([t["user_id"].to_numpy() for t in per_target]))
    num, den = np.zeros((len(per_target), users.size)), np.zeros((len(per_target), users.size))
    for i, t in enumerate(per_target):
        at = np.searchsorted(users, t["user_id"].to_numpy())
        num[i, at], den[i, at] = t["num"].to_numpy(), t["den"].to_numpy()
    if users.size == 0 or (den.sum(1) == 0).any():
        return CI(float("nan"), float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    m, stats = users.size, []
    for start in range(0, n_boot, _CHUNK):
        w = rng.multinomial(m, np.full(m, 1 / m), size=min(_CHUNK, n_boot - start))
        d = w @ den.T
        ok = (d > 0).all(1)  # 某目标一个有效用户都没抽到时，该次重采样无定义
        stats.append(((w @ num.T)[ok] / d[ok]).mean(1))
    lo, hi = np.percentile(np.concatenate(stats), [2.5, 97.5])
    return CI(float((num.sum(1) / den.sum(1)).mean()), float(lo), float(hi))


# ---- Top-K 回放：长播数 / 命中数 ----


def _hits(tables: list[pl.DataFrame], k: int) -> tuple[np.ndarray, np.ndarray]:
    """每个种子、每个用户的（长播数，命中数），形状均为（种子，用户）"""
    keys = ["user_id", "video_id", "date", "long_view"]
    first = tables[0].select(keys).sort(keys)
    if any(not t.select(keys).sort(keys).equals(first) for t in tables[1:]):
        raise ValueError("各表的曝光不一致，无法配对比较")
    hit = pl.col("rank") <= k
    per_seed = [t.group_by("user_id").agg(num=(hit * pl.col("long_view")).sum(), den=hit.sum()).sort("user_id")
                for t in tables]
    return tuple(np.stack([t[c].to_numpy().astype(np.float64) for t in per_seed]) for c in ("num", "den"))


def topk_seed_rates(tables: list[pl.DataFrame], k: int) -> list[float]:
    """每个种子在随机曝光中名次不超过 k 的样本的长播率；没有命中时为 nan"""
    num, den = (x.sum(1) for x in _hits(tables, k))
    return [n / d if d else float("nan") for n, d in zip(num.tolist(), den.tolist())]


def _bootstrap_ratio(num: np.ndarray, den: np.ndarray, sign: np.ndarray, n_boot: int, seed: int) -> CI:
    """先算每行（一个种子）的比率，再按 sign 加权求和。各行命中数不同，不能合并后再算比率"""
    if (den.sum(1) == 0).any():
        return CI(float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m, stats = den.shape[1], []
    for start in range(0, n_boot, _CHUNK):
        w = rng.multinomial(m, np.full(m, 1 / m), size=min(_CHUNK, n_boot - start))
        d = w @ den.T
        ok = (d > 0).all(1)  # 某个种子一次命中都没抽到时，该次重采样无定义
        stats.append((w @ num.T)[ok] / d[ok] @ sign)
    lo, hi = np.percentile(np.concatenate(stats), [2.5, 97.5])
    return CI(float(num.sum(1) / den.sum(1) @ sign), float(lo), float(hi))


def topk_rate(tables: list[pl.DataFrame], k: int, n_boot: int, seed: int = 42) -> CI:
    """tables 为每个种子一张名次表（user_id, video_id, date, long_view, rank）"""
    num, den = _hits(tables, k)
    return _bootstrap_ratio(num, den, np.full(len(tables), 1 / len(tables)), n_boot, seed)


def bootstrap_ratio_diff(a: list[pl.DataFrame], b: list[pl.DataFrame], k: int, n_boot: int, seed: int = 42) -> CI:
    """Top-K 长播率的配对差值 a - b，两组使用同一组重采样用户"""
    num, den = _hits([*a, *b], k)
    return _bootstrap_ratio(num, den, np.repeat([1 / len(a), -1 / len(b)], [len(a), len(b)]), n_boot, seed)
