"""训练前的数据审计：样本量、正样本率、tab 界面类型、GAUC 可计算范围"""
from __future__ import annotations

import polars as pl
from omegaconf import DictConfig

from feedrec.data.labels import add_labels, detect_single_column_tabs, tab_profile
from feedrec.data.schema import TARGETS
from feedrec.data.split import assign_split
from feedrec.quality.contracts import DataContractViolation, check_temporal_disjoint


def _coverage(df: pl.DataFrame, target: str) -> pl.DataFrame:
    """每个切分 × 流量下，有多少用户至少有一天同时含正负样本（GAUC 按用户×天分组）"""
    keys = ["split", "is_rand"]
    per_day = df.filter(pl.col(target).is_not_null()).group_by(*keys, "user_id", "date").agg(
        n=pl.len(), pos=pl.col(target).sum())
    per_user = per_day.group_by(*keys, "user_id").agg(
        pl.col("n", "pos").sum(), valid=((pl.col("pos") > 0) & (pl.col("pos") < pl.col("n"))).any())
    return per_user.group_by(keys).agg(
        impressions=pl.col("n").sum(), users=pl.len(), imp_per_user=pl.col("n").mean(),
        positive_rate=pl.col("pos").sum() / pl.col("n").sum(), gauc_user_ratio=pl.col("valid").mean(),
    ).with_columns(target=pl.lit(target)).sort(keys)


def run_audit(log: pl.DataFrame, cfg: DictConfig, min_rows: int = 1000) -> dict:
    df = assign_split(log, cfg)
    # 界面类型只用验证期之前的普通流量判断
    past = df.filter(pl.col("split").is_in(["warmup", "train"]) & (pl.col("is_rand") == 0))
    single_tabs = detect_single_column_tabs(past, min_rows=min_rows)
    df = add_labels(df, single_tabs)
    daily = df.group_by("date", "is_rand").agg(
        pl.len().alias("impressions"), pl.col("user_id").n_unique().alias("users"),
        *[pl.col(t).mean() for t in TARGETS],
    ).sort("date", "is_rand").with_columns(pl.col("date").cast(pl.Utf8))
    try:
        check_temporal_disjoint(df)
        disjoint = True
    except DataContractViolation:
        disjoint = False
    return {
        "detected_single_tabs": single_tabs,
        "temporal_disjoint": disjoint,
        "tabs": tab_profile(past).with_columns(share=pl.col("n") / past.height).to_dicts(),
        "daily": daily.to_dicts(),
        "coverage": pl.concat([_coverage(df, t) for t in TARGETS]).to_dicts(),
    }


_HEADERS = {
    "tab": "tab", "n": "曝光数", "share": "占比", "click_rate": "点击率",
    "p_play_given_unclicked": "未点击但有播放的比例", "date": "日期", "is_rand": "随机流量",
    "impressions": "曝光数", "users": "用户数", "is_click": "点击率", "long_view": "长播率",
    "is_like": "点赞率", "is_skip": "秒滑率", "split": "切分", "target": "目标",
    "imp_per_user": "人均曝光", "positive_rate": "正样本率", "gauc_user_ratio": "可计算 GAUC 的用户占比",
}


def _table(rows: list[dict]) -> str:
    def fmt(v: object) -> str:
        return "—" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)

    if not rows:
        return "（无数据）"
    cols = list(rows[0])
    lines = ["| " + " | ".join(_HEADERS[c] for c in cols) + " |", "|" + "---|" * len(cols)]
    return "\n".join(lines + ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows])


def render_audit(result: dict) -> str:
    return "\n\n".join([
        "# 数据审计", f"单列 tab（自动识别，需人工确认）：{result['detected_single_tabs']}",
        f"各切分时间不重叠：{'是' if result['temporal_disjoint'] else '**否**'}",
        f"清洗时删除的行数：{result.get('cleaning', '未提供')}",
        "## 评估覆盖", _table(result["coverage"]),
        "## tab 界面类型", _table(result["tabs"]),
        "## 每日流量", _table(result["daily"]),
    ]) + "\n"
