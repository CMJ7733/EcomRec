"""M4 训练前的审计：历史够不够长、同类目够不够多、真实长播中冷视频占多少。只有计数，不涉及模型"""
from __future__ import annotations

import numpy as np
import polars as pl
from omegaconf import DictConfig

from feedrec.data.split import SPLITS, split_bounds
from feedrec.recall.data import new_long_views

_LENGTHS = (50, 200, 1000)
_HEAT_EDGES = [1, 5, 20]
_N_SAMPLE = 2000


def history_length(log: pl.DataFrame) -> pl.DataFrame:
    """普通流量每条样本加一列 history：该用户在前一天及以前的普通曝光条数"""
    std = log.filter(pl.col("is_rand") == 0)
    daily = std.group_by("user_id", "date").len("n").sort("user_id", "date").with_columns(
        history=(pl.col("n").cum_sum().over("user_id") - pl.col("n")).cast(pl.Int64))
    return std.join(daily.drop("n"), on=["user_id", "date"], how="left")


def bucket_labels(edges: list[int]) -> list[str]:
    """[1, 5, 20] → 0、1–4、5–19、≥20"""
    lows = [0, *edges]
    spans = [str(lo) if hi - lo == 1 else f"{lo}–{hi - 1}" for lo, hi in zip(lows, edges)]
    return [*spans, f"≥{edges[-1]}"]


def cold_shares(truth: pl.DataFrame, edges: list[int]) -> dict[str, float]:
    at = np.searchsorted(edges, truth["n_prior"].to_numpy(), side="right")
    counts = np.bincount(at, minlength=len(edges) + 1)
    return dict(zip(bucket_labels(edges), (counts / max(counts.sum(), 1)).tolist()))


def _same_category(log: pl.DataFrame, videos: pl.DataFrame, spans: tuple[int, ...]) -> dict[str, float]:
    """测试段抽样：最近 L 条历史中与候选同一级类目的条数中位数。未知类目不算同类目"""
    std = log.filter(pl.col("is_rand") == 0).select("user_id", "video_id", "date", "time_ms", "split").join(
        videos.select("video_id", "cat1"), on="video_id", how="left").with_columns(
        pl.col("cat1").fill_null(0)).sort("user_id", "time_ms").with_row_index("row")
    start = std.group_by("user_id").agg(start=pl.col("row").min())
    end = std.group_by("user_id", "date").agg(end=pl.col("row").min())
    test = std.filter((pl.col("split") == "test") & (pl.col("cat1") > 0))
    rows = test.sample(min(_N_SAMPLE, test.height), seed=0).join(start, on="user_id").join(end, on=["user_id", "date"])
    cat = std["cat1"].to_numpy()
    return {str(n): float(np.median([
        (cat[max(s, e - n):e] == c).sum() for s, e, c in rows.select("start", "end", "cat1").iter_rows()]))
        for n in spans}


def run_audit_m4(log: pl.DataFrame, videos: pl.DataFrame, captions: pl.DataFrame, cfg: DictConfig) -> dict:
    """log 须已带切分"""
    lengths = history_length(log).group_by("split").agg(
        rows=pl.len(),
        **{f"p{q}": pl.col("history").quantile(q / 100) for q in (10, 50, 90)},
        **{f"ge{n}": (pl.col("history") >= n).mean() for n in _LENGTHS},
    ).sort(pl.col("split").replace_strict({s: i for i, s in enumerate(SPLITS)}))
    truth = {}
    for split in ("valid", "test"):
        t = new_long_views(log, *split_bounds(cfg, split))
        truth[split] = {"n": t.height, "queries": t.select("user_id", "date").n_unique(),
                        "shares": cold_shares(t, _HEAT_EDGES)}
    first = log.group_by("video_id").agg(first=pl.col("date").min())
    seen = videos.join(first, on="video_id")
    has_text = captions.filter(pl.col("text") != "").select("video_id")
    return {
        "history": lengths.to_dicts(), "same_category": _same_category(log, videos, _LENGTHS[1:]), "truth": truth,
        "videos": {
            "n": seen.height, "no_upload_date": float(seen["upload_dt"].is_null().mean()),
            "upload_after_exposure": float((seen["upload_dt"] > seen["first"]).fill_null(False).mean()),
            "no_category": float((seen["cat1"] == 0).mean()),
            "with_caption": seen.join(has_text, on="video_id", how="semi").height / seen.height,
        },
    }


def render_audit_m4(result: dict) -> str:
    lines = ["## M4：历史长度", "", "普通流量每条样本在前一天及以前的普通曝光条数。", "",
             "| 切分 | 样本数 | 10% 分位 | 中位数 | 90% 分位 | 达到 50 条 | 达到 200 条 | 达到 1000 条 |", "|" + "---|" * 8]
    for r in result["history"]:
        nums = " | ".join(f"{r[f'p{q}']:.0f}" for q in (10, 50, 90))
        lines.append(f"| {r['split']} | {r['rows']} | {nums} | " + " | ".join(f"{r[f'ge{n}']:.4f}" for n in _LENGTHS) + " |")
    lines += ["", "测试段抽样，历史中与候选同一级类目的条数中位数："
              + "；".join(f"最近 {k} 条中 {v:.0f} 条" for k, v in result["same_category"].items()) + "。", "",
              "## M4：真实长播按此前曝光次数的占比", "",
              "此前曝光为 0 的视频，热门与 ItemCF 不可能召回。", ""]
    labels = bucket_labels(_HEAT_EDGES)
    lines += ["| 切分 | 真实长播数 | 查询数（用户×天） | " + " | ".join(labels) + " |", "|" + "---|" * (3 + len(labels))]
    lines += [f"| {s} | {t['n']} | {t['queries']} | " + " | ".join(f"{t['shares'][b]:.4f}" for b in labels) + " |"
              for s, t in result["truth"].items()]
    v = result["videos"]
    lines += ["", "## M4：视频信息", "",
              f"出现过的视频 {v['n']} 个；缺上传日期 {v['no_upload_date']:.4f}；上传日期晚于首次曝光 "
              f"{v['upload_after_exposure']:.4f}；类目未知 {v['no_category']:.4f}；有文案 {v['with_caption']:.4f}。"]
    return "\n".join(lines) + "\n"
