"""行为序列：全部普通流量存成一张事件表，每条样本只记它的历史在表中的起止行号。

单独存放在特征目录的 seq/ 下，不改动主特征。历史为左闭右开区间：
seq_start–seq_end 截止到前一天；seq_start–seq_end_rt 另含当天在当前曝光之前已播完的部分。不导入 torch。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import DictConfig

from feedrec.data.labels import add_labels
from feedrec.data.split import assign_split
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import SPLIT_FILTERS, attach_play_time, feature_dir, load_manifest
from feedrec.quality.contracts import DataContractViolation
from feedrec.utils.io import read_parquet, write_json, write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

N_FEEDBACK = 6  # 0 留给空位
_ORDER = ["user_id", "time_ms", "video_id"]
_DAY_SPAN = 100_000  # 大于任何日期编号，用于把（用户，天）合成一个有序的键


def seq_dir(cfg: DictConfig) -> Path:
    return feature_dir(cfg) / "seq"


def _day(col: str = "date") -> pl.Expr:
    """距 1970-01-01 的天数"""
    return pl.col(col).cast(pl.Date).to_physical().cast(pl.Int64)


def event_table(standard: pl.DataFrame, pipe: FeaturePipeline) -> pl.DataFrame:
    """standard 为带标签的普通流量。known_ms 为该用户到这条为止的反馈全部产生的时刻；long_view 只供打乱检验用"""
    rows = standard.sort(_ORDER, maintain_order=True)
    feedback = (
        pl.when(pl.col("is_like") == 1).then(5).when(pl.col("long_view") == 1).then(4)
        .when(pl.col("is_skip") == 1).then(3).when(pl.col("is_click") == 1).then(2).otherwise(1))
    ids = pipe.encode_items(rows.select("video_id", "duration_ms")).select("video_id_idx", "author_id_idx", "cat1_idx")
    known = (pl.col("time_ms") + pl.col("play_time_ms")).cum_max().over("user_id")
    return rows.select("user_id", day=_day(), time_ms="time_ms", known_ms=known, feedback=feedback.cast(pl.Int8),
                       long_view=pl.col("long_view").cast(pl.Int8)).hstack(ids)


def pointers(events: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """rows 含 user_id, date, time_ms，保持行序。没有出现在事件表中的用户得到空区间"""
    users = events["user_id"].unique().sort().to_numpy()
    ev_user = np.searchsorted(users, events["user_id"].to_numpy())
    user_id = rows["user_id"].to_numpy()
    user = np.searchsorted(users, user_id)
    known = users[np.minimum(user, users.size - 1)] == user_id

    t0 = min(events["time_ms"].min(), rows["time_ms"].min())
    span = max(events["known_ms"].max(), rows["time_ms"].max()) - t0 + 1

    def first_not_before(ev: np.ndarray, at: np.ndarray, width: int) -> np.ndarray:
        """同一用户中第一条取值不小于 at 的事件行号"""
        return np.where(known, np.searchsorted(ev_user * width + ev, user * width + at), 0)

    day, known_at = events["day"].to_numpy(), events["known_ms"].to_numpy() - t0
    end = first_not_before(day, rows.select(_day())["date"].to_numpy(), _DAY_SPAN)
    finished = first_not_before(known_at, rows["time_ms"].to_numpy() - t0, int(span))
    return pl.DataFrame({
        "seq_start": first_not_before(day, np.zeros_like(user), _DAY_SPAN),
        "seq_end": end,
        "seq_end_rt": np.maximum(end, finished),  # 前一天异常长的播放不应挡住整段历史
        "seq_time": rows["time_ms"],
    }, schema=dict.fromkeys(("seq_start", "seq_end", "seq_end_rt", "seq_time"), pl.Int64))


def check_cutoff(events: pl.DataFrame, ptr: pl.DataFrame, rows: pl.DataFrame, n: int = 500) -> None:
    """抽样核对：区间内全部是该用户截止点之前的事件，且一条不漏"""
    at = np.random.default_rng(0).choice(rows.height, min(n, rows.height), replace=False)
    user, day, known = (events[c].to_numpy() for c in ("user_id", "day", "known_ms"))
    picked = rows[at].select("user_id", "time_ms", day=_day()).hstack(ptr[at].drop("seq_time"))
    for r in picked.iter_rows(named=True):
        lo, hi = np.searchsorted(user, [r["user_id"], r["user_id"] + 1])
        want = {"seq_start": lo if hi > lo else 0,
                "seq_end": lo + int((day[lo:hi] < r["day"]).sum()) if hi > lo else 0,
                "seq_end_rt": lo + int(((known[lo:hi] < r["time_ms"]) | (day[lo:hi] < r["day"])).sum()) if hi > lo else 0}
        if any(r[k] != v for k, v in want.items()):
            raise DataContractViolation(f"序列截止点有误：{r}，应为 {want}")


def build_sequence_data(cfg: DictConfig) -> None:
    main = load_manifest(cfg)["build_id"]
    pipe = FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False)
    df = assign_split(read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet"), cfg)
    df = add_labels(df, list(cfg.single_column_tabs))
    standard = df.filter(pl.col("is_rand") == 0).with_row_index("_row")
    events = event_table(standard, pipe)
    # 日志行号 → 事件行号：排序是稳定的，前三列并列的行也能一一对应
    position = np.empty(standard.height, dtype=np.int64)
    position[standard.sort(_ORDER, maintain_order=True)["_row"].to_numpy()] = np.arange(standard.height)

    out = seq_dir(cfg)
    (out / "manifest.json").unlink(missing_ok=True)  # 重建期间视为不完整
    tables = {"events": events}
    for name, (split, rand) in SPLIT_FILTERS.items():
        feats = read_parquet(feature_dir(cfg) / f"{name}.parquet")
        attach_play_time(cfg, name, feats)  # 行序与当前日志一致，否则指针会错位
        ptr = pointers(events, feats)
        check_cutoff(events, ptr, feats)
        own = pl.Series("event_row", [None] * feats.height, dtype=pl.Int64)
        if rand == 0:
            own = pl.Series("event_row", position[(standard["split"] == split).to_numpy()])
            if not (events["video_id_idx"][own] == feats["video_id_idx"]).all():
                raise DataContractViolation("事件表与主特征的视频编号不一致：需重新运行 03_features.py")
        tables[f"ptr_{name}"] = ptr.with_columns(own)
        log.info(f"{name}：{ptr.height:,} 条，历史中位数 {(ptr['seq_end'] - ptr['seq_start']).median():.0f} 条")

    md5 = hashlib.md5()
    for name, table in tables.items():
        path = out / f"{name}.parquet"
        # 指纹取自文件字节，内容相同就不重写，避免无谓的重训
        if not (path.exists() and read_parquet(path).equals(table)):
            write_parquet(table, path)
        md5.update(path.read_bytes())
    write_json({"main": main, "build_id": md5.hexdigest()[:12]}, out / "manifest.json")


def seq_build_id(cfg: DictConfig) -> str:
    f = seq_dir(cfg) / "manifest.json"
    manifest = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if manifest.get("main") != load_manifest(cfg)["build_id"]:
        raise DataContractViolation(f"没有与当前主特征对应的行为序列（{f.parent}）：请先运行 10_sequence_data.py")
    return manifest["build_id"]


def load_events(cfg: DictConfig) -> pl.DataFrame:
    seq_build_id(cfg)
    return read_parquet(seq_dir(cfg) / "events.parquet")


def load_pointers(cfg: DictConfig, split: str) -> pl.DataFrame:
    """与 {split}.parquet 逐行对应"""
    seq_build_id(cfg)
    return read_parquet(seq_dir(cfg) / f"ptr_{split}.parquet")
