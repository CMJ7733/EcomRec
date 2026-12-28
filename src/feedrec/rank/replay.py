"""随机流量回放：给每个用户的全部候选打长播分，得到随机曝光样本的名次"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig

from feedrec.data.split import assign_split, split_bounds
from feedrec.eval.debias_runs import PRIMARY, debias_run_dir, replay_file, select_variants
from feedrec.eval.replay import candidate_videos
from feedrec.features.pipeline import FeaturePipeline
from feedrec.rank.debias import DebiasRunner
from feedrec.utils.device import pick_device
from feedrec.utils.io import read_parquet, write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

_BATCH = 1 << 17


def _score(net: nn.Module, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
    """直接用 logit 排序，且不开混合精度：低精度和 sigmoid 饱和都会造成同分"""
    return torch.cat([net(d, s).squeeze(-1) for d, s in zip(dense.split(_BATCH), sparse.split(_BATCH))])


def replay_ranks(
    cfg: DictConfig, pipe: FeaturePipeline, nets: dict[str, nn.Module], log_df: pl.DataFrame,
) -> dict[str, pl.DataFrame]:
    """每个网络一张表，每行是测试段的一次随机曝光及其视频在全部候选中的名次。

    固定用测试段第一天的特征，滚动统计因此只含测试之前的日志。
    名次为得分不低于它的候选数，同分取最差名次：输出常数的模型不应全部进入 Top-K。
    """
    device, r = pick_device(), cfg.debias.replay
    videos = candidate_videos(log_df)
    shown = log_df.filter((pl.col("split") == "test") & (pl.col("is_rand") == 1)).select(
        "user_id", "video_id", "date", "long_view").sort("user_id", maintain_order=True)
    users = shown["user_id"].unique().sort()
    for net in nets.values():
        net.to(device).eval()

    ranks: dict[str, list[np.ndarray]] = {name: [] for name in nets}
    started, n_chunks = time.perf_counter(), -(-users.len() // r.users_per_chunk)
    for i in range(n_chunks):
        chunk = users.slice(i * r.users_per_chunk, r.users_per_chunk)
        rows = chunk.to_frame().join(videos, how="cross", maintain_order="left_right").with_columns(
            date=pl.lit(split_bounds(cfg, "test")[0]), hour=pl.lit(r.hour, dtype=pl.Int64), tab=pl.lit(cfg.debias.tab, dtype=pl.Int64))
        feats = pipe.transform(rows)
        dense = torch.tensor(feats.select(pipe.dense).to_numpy(), dtype=torch.float32, device=device)
        sparse = torch.tensor(feats.select(pipe.sparse).to_numpy(), dtype=torch.long, device=device)
        mine = shown.filter(pl.col("user_id").is_between(chunk[0], chunk[-1]))
        u, v = (torch.tensor(np.searchsorted(a.to_numpy(), mine[c].to_numpy()), device=device)
                for a, c in ((chunk, "user_id"), (videos["video_id"], "video_id")))
        with torch.no_grad():
            for name, net in nets.items():
                scores = _score(net, dense, sparse).view(chunk.len(), videos.height)
                ranks[name].append((scores[u] >= scores[u, v][:, None]).sum(1).cpu().numpy())
        if i == 0:
            log.info(f"回放第 1/{n_chunks} 块用时 {(t := time.perf_counter() - started):.1f} 秒，预计共 {t * n_chunks / 60:.1f} 分钟")
    return {name: shown.with_columns(rank=pl.Series(np.concatenate(r))) for name, r in ranks.items()}


def run_replay(cfg: DictConfig, pipe: FeaturePipeline) -> None:
    """为选中的各组、各种子写出名次表；已有的跳过"""
    dirs = [debias_run_dir(cfg, v, s) for v in select_variants(cfg).values() for s in cfg.debias.seeds]
    todo = [d for d in dirs if not replay_file(cfg, d).exists()]
    if not todo:
        log.info("回放已完成，跳过")
        return
    nets = {}
    for d in todo:
        runner = DebiasRunner(cfg, pipe)
        runner.load(d)
        nets[d.name] = runner.net(PRIMARY)
    log_df = assign_split(read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet"), cfg)
    for name, table in replay_ranks(cfg, pipe, nets, log_df).items():
        write_parquet(table, replay_file(cfg, Path(cfg.work_dir) / "runs" / name))
