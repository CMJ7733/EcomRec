"""数据契约：任何一项不满足都终止流程"""
from __future__ import annotations

import polars as pl
from omegaconf import DictConfig

from feedrec.data.schema import FORBIDDEN_COLUMNS, OUTCOME_COLUMNS
from feedrec.data.split import SPLITS


class DataContractViolation(Exception):  # noqa: N818
    """数据契约被违反"""


def require_locked(cfg: DictConfig) -> None:
    if not cfg.split_locked or not cfg.single_column_tabs:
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
