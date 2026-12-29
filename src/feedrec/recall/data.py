"""全库召回的真实长播、视频库与过滤条件。不导入 torch"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import DictConfig

from feedrec.data.split import split_bounds
from feedrec.features.pipeline import FeaturePipeline
from feedrec.quality.contracts import DataContractViolation
from feedrec.utils.io import read_parquet


def _prior_exposures(log: pl.DataFrame, rows: pl.DataFrame) -> pl.Series:
    """rows 含 video_id 与 date：该视频在 date 之前的普通曝光次数"""
    daily = log.filter(pl.col("is_rand") == 0).group_by("video_id", "date").len("n").sort("date")
    # 某天的累计次数从次日起可见
    total = daily.select("video_id", pl.col("date").dt.offset_by("1d"),
                         total=pl.col("n").cum_sum().over("video_id").cast(pl.Int64)).sort("date")
    out = rows.with_row_index("_i").sort("date").join_asof(total, on="date", by="video_id", strategy="backward",
                                                               check_sortedness=False)  # 两边都已按 date 排序
    return out.sort("_i")["total"].fill_null(0).rename("n_prior")


def new_long_views(log: pl.DataFrame, lo: date, hi: date) -> pl.DataFrame:
    """真实长播：[lo, hi] 内普通流量的长播，且该用户在当天之前从未见过该视频（含随机曝光），按天去重。

    输出 user_id, date, video_id, n_prior；n_prior 为当天之前该视频的普通曝光次数。
    """
    keys = ["user_id", "video_id"]
    hits = log.filter(
        pl.col("date").is_between(lo, hi) & (pl.col("is_rand") == 0) & (pl.col("long_view") == 1)
    ).select("user_id", "date", "video_id").unique()
    first = log.join(hits.select(keys).unique(), on=keys, how="semi").group_by(keys).agg(first=pl.col("date").min())
    out = hits.join(first, on=keys).filter(pl.col("first") == pl.col("date")).drop("first").sort(
        "user_id", "date", "video_id")
    return out.with_columns(_prior_exposures(log, out))


def day_number(d: date) -> int:
    """距 1970-01-01 的天数"""
    return (d - date(1970, 1, 1)).days


def _day(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Date).to_physical().cast(pl.Int64)


@dataclass(frozen=True)
class Corpus:
    """一个评估切分的全部召回输入。物品以在 library 中的行号表示"""

    library: pl.DataFrame     # item, video_id, upload_dt, 各编号列, log_duration；按 video_id 排序
    avail_day: np.ndarray     # 从哪一天起可推荐
    first_day: np.ndarray     # 首次曝光（任意流量）的日期
    queries: pl.DataFrame     # user_id, date
    truth: pl.DataFrame       # user_id, date, item, heat, fresh（后两列为分桶编号，上传日期未知为 -1）
    positives: pl.DataFrame   # 普通流量的长播：user_id, day, time_ms, item；按用户、时间排序
    seen: pl.DataFrame        # user_id, item, day（该用户首次看到的日期）；按用户、日期排序

    @classmethod
    def build(cls, cfg: DictConfig, pipe: FeaturePipeline, split: str) -> Corpus:
        log = read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet")
        r = cfg.recall
        return make_corpus(log, build_library(log, pipe), *split_bounds(cfg, split), list(r.heat_edges), list(r.fresh_edges))

    @cached_property
    def _seen_arrays(self) -> tuple[np.ndarray, ...]:
        return tuple(self.seen[c].to_numpy() for c in ("user_id", "day", "item"))

    def blocked(self, user_id: int, day: int) -> np.ndarray:
        """该用户在 day 之前见过的物品，含随机曝光"""
        user, first, item = self._seen_arrays
        lo, hi = np.searchsorted(user, [user_id, user_id + 1])
        return item[lo:lo + np.searchsorted(first[lo:hi], day)]


def build_library(log: pl.DataFrame, pipe: FeaturePipeline) -> pl.DataFrame:
    """清洗后日志中出现过的全部视频。是否可推荐由 avail_day 决定，不看是否在库中"""
    videos = log.group_by("video_id").agg(duration_ms=pl.col("duration_ms").min()).sort("video_id")
    mean, std = pipe.scaler["log_duration"]
    return videos.hstack(pipe.encode_items(videos)).join(
        pipe.upload_dates(), on="video_id", how="left", maintain_order="left",
    ).with_columns(log_duration=((pl.col("duration_ms").log1p() - mean) / std).cast(pl.Float32)).with_row_index(
        "item").cast({"item": pl.Int64})


def make_corpus(
    log: pl.DataFrame, library: pl.DataFrame, lo: date, hi: date, heat_edges: list[int], fresh_edges: list[int],
) -> Corpus:
    log = log.join(library.select("video_id", "item"), on="video_id")
    first = library.select("item").join(log.group_by("item").agg(first=_day("date").min()), on="item", how="left",
                                        maintain_order="left")["first"]
    # 上传日期缺失，或晚于首次曝光时，只有曝光过才能确定它存在，因此从首次曝光的次日起可用
    upload = library.select(_day("upload_dt"))["upload_dt"]
    avail = pl.DataFrame({"a": upload, "b": first + 1}).select(pl.min_horizontal("a", "b"))["a"].to_numpy()

    truth = new_long_views(log, lo, hi).join(
        library.select("video_id", "item", "upload_dt"), on="video_id").sort("user_id", "date", "item")
    age = (pl.col("date") - pl.col("upload_dt")).dt.total_days()
    heat = np.searchsorted(heat_edges, truth["n_prior"].to_numpy(), side="right")
    fresh = np.searchsorted(fresh_edges, truth.select(age.fill_null(0))["date"].to_numpy(), side="right")
    truth = truth.select("user_id", "date", "item", heat=pl.Series(heat, dtype=pl.Int64),
                         fresh=pl.when(pl.col("upload_dt").is_null()).then(-1).otherwise(pl.Series(fresh, dtype=pl.Int64)))
    return Corpus(
        library=library, avail_day=avail, first_day=first.to_numpy(),
        queries=truth.select("user_id", "date").unique().sort("user_id", "date"), truth=truth,
        positives=log.filter((pl.col("is_rand") == 0) & (pl.col("long_view") == 1)).select(
            "user_id", _day("date").alias("day"), "time_ms", "item").sort("user_id", "time_ms", "item"),
        seen=log.group_by("user_id", "item").agg(day=_day("date").min()).sort("user_id", "day", "item"),
    )


def check_recs(recs: pl.DataFrame, corpus: Corpus) -> None:
    """推荐结果为 user_id, date, item, rank。三种召回写结果前都要通过"""
    for key in ("item", "rank"):
        if recs.select("user_id", "date", key).is_duplicated().any():
            raise DataContractViolation(f"推荐结果中 {key} 重复")
    rows = recs.with_columns(_d=_day("date"))
    if (corpus.avail_day[rows["item"].to_numpy()] > rows["_d"].to_numpy()).any():
        raise DataContractViolation("推荐了当天还不可用的视频")
    if rows.join(corpus.seen, on=["user_id", "item"]).filter(pl.col("day") < pl.col("_d")).height:
        raise DataContractViolation("推荐了用户已经看过的视频")


def cold_random_recall(corpus: Corpus, k: int) -> float:
    """从「可用但从未曝光」的视频中随机推荐 k 个，期望的 Recall。

    视频库只收录这批用户当月看过的视频，从未曝光的视频之后必然会被看到，偏向新视频的模型因此占便宜。
    """
    truth = corpus.truth.with_columns(cold=pl.Series(corpus.first_day[corpus.truth["item"].to_numpy()]) >= _day("date"),
                                      ok=pl.Series(corpus.avail_day[corpus.truth["item"].to_numpy()]) <= _day("date"))
    share = truth.group_by("user_id", "date").agg(cold=(pl.col("cold") & pl.col("ok")).mean())
    pool = {d: int(((corpus.avail_day <= day_number(d)) & (corpus.first_day >= day_number(d))).sum())
            for d in share["date"].unique()}
    size = share["date"].replace_strict(pool, return_dtype=pl.Int64)
    return float((share["cold"] * (size.clip(upper_bound=k) / size).fill_nan(0)).mean())
