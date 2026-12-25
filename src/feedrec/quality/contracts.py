"""数据契约：任何一项不满足都终止流程"""
from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl
from omegaconf import DictConfig

from feedrec.data.schema import FORBIDDEN_COLUMNS, OUTCOME_COLUMNS
from feedrec.data.split import SPLITS

if TYPE_CHECKING:
    from feedrec.features.pipeline import FeaturePipeline


class DataContractViolation(Exception):  # noqa: N818
    """数据契约被违反"""


def require_locked(cfg: DictConfig) -> None:
    if not cfg.split_locked or cfg.single_column_tabs is None:
        raise DataContractViolation(
            "切分或单列 tab 尚未锁定：请先运行 02_audit.py，人工确认审计结果后更新配置"
        )


def check_temporal_disjoint(df: pl.DataFrame) -> None:
    bounds = {
        r["split"]: (r["lo"], r["hi"])
        for r in df.group_by("split").agg(lo=pl.col("time_ms").min(), hi=pl.col("time_ms").max()).to_dicts()
    }
    missing = [s for s in SPLITS if s not in bounds]
    if missing:
        raise DataContractViolation(f"切分为空：{missing}")
    for prev, nxt in zip(SPLITS, SPLITS[1:]):
        if bounds[prev][1] >= bounds[nxt][0]:
            raise DataContractViolation(f"{prev} 与 {nxt} 时间重叠")


def check_feature_columns(names: list[str]) -> None:
    bad = [n for n in names if n.removesuffix("_idx") in FORBIDDEN_COLUMNS | OUTCOME_COLUMNS]
    if bad:
        raise DataContractViolation(f"特征中含禁用列：{bad}")


def check_rolling_integrity(pipeline: FeaturePipeline, log: pl.DataFrame, rows: pl.DataFrame) -> None:
    """抽样核对：从管线输出还原的滚动长播率，须等于逐行过滤原始日志重算的结果"""
    out = pipeline.transform(rows)
    for prefix, key in (("video", "video_id"), ("user", "user_id")):
        mean0, strength = pipeline.prior(prefix, "long_view")
        for w in pipeline.windows:
            col = f"{prefix}_long_view_{w}d"
            mean, std = pipeline.scaler[col]
            for r in out.select(key, "date", col).to_dicts():
                hist = log.filter(
                    (pl.col(key) == r[key]) & (pl.col("date") < r["date"])
                    & (pl.col("date") >= r["date"] - timedelta(days=w)))
                want = (hist["long_view"].sum() + mean0 * strength) / (hist.height + strength)
                if abs(r[col] * std + mean - want) > 1e-5:
                    raise DataContractViolation(f"滚动统计与重算不一致：{col} {r}，应为 {want:.6f}")


def check_parity(pipeline: FeaturePipeline, rows: pl.DataFrame) -> None:
    """离线批量与逐行在线计算必须一致"""
    batch = pipeline.transform(rows)
    for i in range(rows.height):
        if not pipeline.transform(rows[i]).equals(batch[i]):
            raise DataContractViolation(f"第 {i} 行离线与在线特征不一致")
