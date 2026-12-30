"""DIN / SIM 序列模型。各组网络与参数量相同，只差能看到多长的历史。本模块不得导入 lightgbm"""
from __future__ import annotations

import shutil
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig

from feedrec.eval.m4_runs import SeqVariant, seq_run_dir
from feedrec.eval.results import evaluate, save_predictions, save_run
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.sequence import N_FEEDBACK, load_events, load_pointers
from feedrec.rank.multitask import Encoder, _mlp, _tower, count_params
from feedrec.rank.run import feature_loader, pending
from feedrec.rank.trainer import TensorData, predict, to_tensors, train_model
from feedrec.utils.io import atomic_write, write_json, write_parquet
from feedrec.utils.logger import get_logger
from feedrec.utils.seed import set_seed

log = get_logger(__name__)

NET_FILE = "net.pt"
_N_GAPS = 16
_ITEM_COLUMNS = ("video_id_idx", "author_id_idx", "cat1_idx")


def select_window(
    cat1: torch.Tensor, start: torch.Tensor, end: torch.Tensor, query_cat: torch.Tensor, span: int, k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在每行最近 span 条历史 [start, end) 中取 k 条：先取同类目的，再用最近的补满。

    span == k 时恰为最近 k 条（DIN），更大时为类目硬检索（SIM）。返回行号与是否有效；类目 0 为未知，不算同类目。
    """
    offset = torch.arange(span, device=end.device)
    pos = end[:, None] - 1 - offset
    ok = pos >= start[:, None]
    same = ok & (cat1[pos.clamp(min=0)] == query_cat[:, None]) & (query_cat[:, None] > 0)
    key = same.long() * 2 * span + ok.long() * span + (span - 1 - offset)
    idx = key.topk(min(k, span), dim=1).indices
    return pos.gather(1, idx).clamp(min=0), ok.gather(1, idx)


def gap_bucket(gap_ms: torch.Tensor) -> torch.Tensor:
    """floor(log2(1 + 分钟数))，截到 15。用整数边界比较，避免浮点取对数的误差"""
    edges = 2 ** torch.arange(1, _N_GAPS, device=gap_ms.device) - 1
    return torch.bucketize(gap_ms // 60_000, edges, right=True)


class SeqNet(nn.Module):
    """M2 单塔加目标注意力。sparse 的最后三列为历史起点、终点与样本时间"""

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline, span: int) -> None:
        super().__init__()
        net, seq, single = cfg.net, cfg.seq, cfg.single
        self.span, self.top_k = span, seq.top_k
        self.encoder = Encoder(len(pipe.dense), [pipe.vocab_sizes[s] for s in pipe.sparse], net.embedding_dim)
        self._item = [pipe.sparse.index(c) for c in _ITEM_COLUMNS]
        self.item_dim = len(_ITEM_COLUMNS) * net.embedding_dim
        self.feedback = nn.Embedding(N_FEEDBACK, seq.feedback_dim)
        self.gap = nn.Embedding(_N_GAPS, seq.gap_dim)
        self.project = nn.Linear(self.item_dim + seq.feedback_dim + seq.gap_dim, self.item_dim)
        layers: list[nn.Module] = []
        in_dim = 4 * self.item_dim
        for h in seq.attention:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.attention = nn.Sequential(*layers, nn.Linear(in_dim, 1))
        self.expert = _mlp(self.encoder.out_dim + self.item_dim, list(single.expert), net.dropout)
        self.tower = _tower(single.expert[-1], list(single.tower), net.dropout)

    def set_events(self, events: pl.DataFrame) -> None:
        """事件表随网络放到设备上，但不进检查点"""
        def put(name: str, columns: list[str], dtype: torch.dtype) -> None:
            values = torch.tensor(events.select(columns).to_numpy(), dtype=dtype)
            self.register_buffer(name, values.to(next(self.parameters()).device), persistent=False)

        put("event_items", list(_ITEM_COLUMNS), torch.int32)
        put("event_feedback", ["feedback"], torch.int32)
        put("event_time", ["time_ms"], torch.int64)

    def _embed_items(self, idx: torch.Tensor) -> torch.Tensor:
        """(..., 3) → (..., 3 × 维度)，与候选共用嵌入表；编号 0 的向量为 0"""
        table = self.encoder
        return (table.embedding(idx + table.offsets[self._item]) * (idx > 0).unsqueeze(-1)).flatten(-2)

    def history(self, sparse: torch.Tensor) -> torch.Tensor:
        """(批, item_dim)；没有历史时为 0。沿用 DIN，注意力不做 softmax，保留兴趣强度"""
        if self.span == 0:
            return torch.zeros(sparse.shape[0], self.item_dim, device=sparse.device)
        query = sparse[:, self._item]
        start, end, now = sparse[:, -3:].unbind(1)
        pos, ok = select_window(self.event_items[:, 2], start, end, query[:, 2], self.span, self.top_k)
        event = self.project(torch.cat([
            self._embed_items(self.event_items[pos].long()), self.feedback(self.event_feedback[pos, 0].long()),
            self.gap(gap_bucket(now[:, None] - self.event_time[pos, 0])),
        ], dim=-1))
        target = self._embed_items(query).unsqueeze(1).expand_as(event)
        weight = self.attention(torch.cat([event, target, event - target, event * target], dim=-1))
        return (event * weight * ok.unsqueeze(-1)).sum(1)

    def forward(self, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
        """返回 logits，形状 (批,)"""
        x = torch.cat([self.encoder(dense, sparse[:, :-3]), self.history(sparse)], dim=1)
        return self.tower(self.expert(x)).squeeze(-1)


class SeqData:
    """各组共用的数据"""

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline) -> None:
        self.cfg, self.pipe, self._load = cfg, pipe, feature_loader(cfg)

    @cached_property
    def events(self) -> pl.DataFrame:
        return load_events(self.cfg)

    def tensors(self, split: str, realtime: bool) -> TensorData:
        end = "seq_end_rt" if realtime else "seq_end"
        df = self._load(split).hstack(load_pointers(self.cfg, split))
        return to_tensors(df, self.pipe.dense, [*self.pipe.sparse, "seq_start", end, "seq_time"], self.cfg.seq.target)

    def net(self, variant: SeqVariant, events: pl.DataFrame | None = None) -> SeqNet:
        net = SeqNet(self.cfg, self.pipe, variant.span)
        net.set_events(self.events if events is None else events)
        return net


def _load_net(data: SeqData, variant: SeqVariant, path: Path, events: pl.DataFrame | None = None) -> SeqNet:
    if not (path / NET_FILE).exists():
        raise FileNotFoundError(f"{path / NET_FILE} 不存在，请先运行 stage=valid")
    net = data.net(variant, events)
    net.load_state_dict(torch.load(path / NET_FILE, map_location="cpu", weights_only=True))
    return net


def _score(net: SeqNet, x: TensorData, batch_size: int) -> np.ndarray:
    return predict(net.to(x.dense.device), x, batch_size * 4)


def _table(x: TensorData, y: np.ndarray, score: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"user_id": x.user_id, "date": x.date, "y": y.astype(np.int64), "score": score})


def run_sequence(data: SeqData, variant: SeqVariant, seed: int, stage: str) -> None:
    cfg = data.cfg
    path = seq_run_dir(cfg, variant, seed)
    todo = pending(path, stage, NET_FILE)
    if not todo:
        return
    path.mkdir(parents=True, exist_ok=True)
    if stage == "valid":
        (path / "placebo.parquet").unlink(missing_ok=True)  # 属于旧权重
        log.info(f"训练 {variant.name} s{seed}")
        set_seed(seed)
        net = data.net(variant)
        history = train_model(net, data.tensors("train", variant.realtime), data.tensors("valid", variant.realtime),
                              cfg.net, path / "ckpt", seed)
        write_json(history, path / "history.json")
        atomic_write(path / NET_FILE, lambda p: torch.save(net.state_dict(), p))
    else:
        net = _load_net(data, variant, path)
    for split in todo:
        x = data.tensors(split, variant.realtime)
        pred = _table(x, x.y.cpu().numpy(), _score(net, x, cfg.net.batch_size))
        save_predictions(path, split, pred)
        metrics = evaluate(pred) | {"params_total": count_params(net)["total"]}
        save_run(cfg, path, {"model": variant.name, "target": cfg.seq.target, "seed": seed}, split, metrics)
        log.info(f"{path.name} {split}：GAUC={metrics['gauc']:.4f} AUC={metrics['auc']:.4f}")
    if stage == "valid":  # 结果写完才删，在此之前断开可从检查点恢复
        shutil.rmtree(path / "ckpt", ignore_errors=True)


# ---- 打乱检验 ----


def permute_outcomes(events: pl.DataFrame, seed: int) -> pl.DataFrame:
    """在每个（用户，天）内把反馈与长播标签一起打乱，事件的位置、视频和时间不变"""
    group = events.select((pl.struct("user_id", "day") != pl.struct("user_id", "day").shift()).fill_null(True).cum_sum())
    # 事件表按用户、时间排序，同组的行相邻，因此组内随机排序就是组内置换
    order = np.lexsort((np.random.default_rng(seed).random(events.height), group.to_series().to_numpy()))
    return events.with_columns(events["feedback"][order], events["long_view"][order])


def placebo(data: SeqData, variant: SeqVariant, seed: int) -> None:
    """打乱后标签与候选无关，GAUC 应为 0.5；偏离说明历史与标签存在统计上的关联，而不是真实信号"""
    path = seq_run_dir(data.cfg, variant, seed)
    if (path / "placebo.parquet").exists():
        return
    events = permute_outcomes(data.events, seed)
    own = load_pointers(data.cfg, "valid")["event_row"]
    x = data.tensors("valid", variant.realtime)
    score = _score(_load_net(data, variant, path, events), x, data.cfg.net.batch_size)
    pred = _table(x, events["long_view"][own].to_numpy(), score)
    write_parquet(pred, path / "placebo.parquet")
    log.info(f"{path.name} 打乱检验：GAUC={evaluate(pred)['gauc']:.4f}")
