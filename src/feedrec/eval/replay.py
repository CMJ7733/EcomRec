"""Top-K 回放的候选集与前提检查。不导入 torch"""
from __future__ import annotations

import polars as pl

_MAX_DISPERSION, _MAX_CORR = 2.0, 0.1


def candidate_videos(log: pl.DataFrame) -> pl.DataFrame:
    """日志中出现过的全部视频及其时长，按 video_id 排序"""
    videos = log.select("video_id", "duration_ms").unique().sort("video_id", "duration_ms")
    if conflict := videos.filter(pl.col("video_id").is_duplicated())["video_id"].unique().sort().to_list():
        raise ValueError(f"{len(conflict)} 个视频在日志中有多个时长，回放无法确定用哪个，例如：{conflict[:5]}")
    return videos


def randomness_check(log: pl.DataFrame) -> dict[str, float | int | bool]:
    """回放要求随机曝光对候选近似均匀。log 须已带切分。

    dispersion 为每个视频曝光次数的方差均值比，均匀曝光时约为 1；
    spearman 为它与测试段之前普通流量曝光次数的相关。没有曝光的候选计 0。
    """
    def counts(name: str, cond: pl.Expr) -> pl.DataFrame:
        return log.filter(cond).group_by("video_id").agg(pl.len().cast(pl.Int64).alias(name))

    is_test, is_rand = pl.col("split") == "test", pl.col("is_rand") == 1
    t = candidate_videos(log).join(counts("shown", is_test & is_rand), on="video_id", how="left").join(
        counts("popular", ~is_test & ~is_rand), on="video_id", how="left").fill_null(0)
    dispersion = t["shown"].var() / t["shown"].mean()
    # 曝光次数全部相同时相关系数无定义，此时与热度无关
    spearman = t.select(pl.corr("shown", "popular", method="spearman")).item()
    spearman = 0.0 if spearman is None or spearman != spearman else spearman
    return {
        "n_videos": t.height, "n_unexposed": int((t["shown"] == 0).sum()), "dispersion": dispersion, "spearman": spearman,
        "uniform": dispersion <= _MAX_DISPERSION and abs(spearman) <= _MAX_CORR}
