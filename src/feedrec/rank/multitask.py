"""多目标网络：MMoE（Ma et al., KDD 2018）与 PLE（Tang et al., RecSys 2020）。

单塔是只有 1 个专家、1 个目标的 MMoE，因此各方案只差在目标之间如何共享。
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from omegaconf import DictConfig

from feedrec.eval.results import WATCH_MODELS
from feedrec.features.pipeline import FeaturePipeline


def _mlp(in_dim: int, hidden: Sequence[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        in_dim = h
    return nn.Sequential(*layers)


def _tower(in_dim: int, hidden: Sequence[int], dropout: float) -> nn.Sequential:
    return nn.Sequential(_mlp(in_dim, hidden, dropout), nn.Linear([in_dim, *hidden][-1], 1))


def _mix(gate: nn.Linear, x: torch.Tensor, experts: list[torch.Tensor]) -> torch.Tensor:
    """按 softmax 门控加权求和，返回 (批, 专家维度)"""
    weights = gate(x).softmax(-1).unsqueeze(-1)
    return (torch.stack(experts, dim=1) * weights).sum(1)


class Encoder(nn.Module):
    """稠密特征与各稀疏特征向量拼接；tab_index 非空时按 tab 对全部向量逐维缩放"""

    def __init__(
        self, dense_dim: int, vocab_sizes: Sequence[int], embedding_dim: int, tab_index: int | None = None,
    ) -> None:
        super().__init__()
        offsets = torch.tensor([0, *vocab_sizes[:-1]]).cumsum(0)
        self.register_buffer("offsets", offsets, persistent=False)
        self.embedding = nn.Embedding(sum(vocab_sizes), embedding_dim)
        nn.init.normal_(self.embedding.weight, std=0.01)
        self.out_dim = dense_dim + len(vocab_sizes) * embedding_dim
        self.tab_index = tab_index
        if tab_index is not None:
            self.tab_scale = nn.Linear(embedding_dim, len(vocab_sizes) * embedding_dim)
            nn.init.zeros_(self.tab_scale.weight)
            nn.init.zeros_(self.tab_scale.bias)

    def forward(self, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
        # 编号 0 表示未知，向量恒为 0
        emb = self.embedding(sparse + self.offsets) * (sparse > 0).unsqueeze(-1)
        flat = emb.flatten(1)
        if self.tab_index is not None:
            flat = flat * 2 * torch.sigmoid(self.tab_scale(emb[:, self.tab_index]))
        return torch.cat([dense, flat], dim=1)


class MMoE(nn.Module):
    def __init__(
        self, encoder: Encoder, n_tasks: int, n_experts: int, expert: Sequence[int],
        tower: Sequence[int], dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.experts = nn.ModuleList(_mlp(encoder.out_dim, expert, dropout) for _ in range(n_experts))
        # 只有一个专家时门恒为 1，不建
        self.gates = nn.ModuleList(
            nn.Linear(encoder.out_dim, n_experts) for _ in range(n_tasks if n_experts > 1 else 0))
        self.towers = nn.ModuleList(_tower(expert[-1], tower, dropout) for _ in range(n_tasks))

    def forward(self, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
        """返回 logits，形状 (批, 目标数)"""
        x = self.encoder(dense, sparse)
        experts = [e(x) for e in self.experts]
        mixed = [_mix(g, x, experts) for g in self.gates] or experts * len(self.towers)
        return torch.cat([t(m) for t, m in zip(self.towers, mixed)], dim=1)


class _Extraction(nn.Module):
    """PLE 的一层：每个目标的专属专家 + 共享专家"""

    def __init__(
        self, in_dim: int, out_dim: int, n_tasks: int, n_shared: int, n_specific: int,
        dropout: float, shared_gate: bool,
    ) -> None:
        super().__init__()

        def group(n: int) -> nn.ModuleList:
            return nn.ModuleList(_mlp(in_dim, [out_dim], dropout) for _ in range(n))

        self.shared = group(n_shared)
        self.specific = nn.ModuleList(group(n_specific) for _ in range(n_tasks))
        self.gates = nn.ModuleList(nn.Linear(in_dim, n_shared + n_specific) for _ in range(n_tasks))
        self.shared_gate = nn.Linear(in_dim, n_shared + n_tasks * n_specific) if shared_gate else None

    def forward(
        self, tasks: list[torch.Tensor], common: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """tasks 为各目标的输入，common 为共享部分的输入"""
        shared = [e(common) for e in self.shared]
        specific = [[e(x) for e in group] for group, x in zip(self.specific, tasks)]
        out = [_mix(g, x, shared + own) for g, x, own in zip(self.gates, tasks, specific)]
        if self.shared_gate is None:
            return out, None
        return out, _mix(self.shared_gate, common, shared + [e for own in specific for e in own])


class PLE(nn.Module):
    def __init__(
        self, encoder: Encoder, n_tasks: int, n_shared: int, n_specific: int, level1: int, level2: int,
        tower: Sequence[int], dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.level1 = _Extraction(encoder.out_dim, level1, n_tasks, n_shared, n_specific, dropout, True)
        self.level2 = _Extraction(level1, level2, n_tasks, n_shared, n_specific, dropout, False)
        self.towers = nn.ModuleList(_tower(level2, tower, dropout) for _ in range(n_tasks))

    def forward(self, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
        """返回 logits，形状 (批, 目标数)"""
        x = self.encoder(dense, sparse)
        tasks, common = self.level1([x] * len(self.towers), x)
        tasks, _ = self.level2(tasks, common)
        return torch.cat([t(h) for t, h in zip(self.towers, tasks)], dim=1)


def build_net(cfg: DictConfig, model: str, pipe: FeaturePipeline, n_tasks: int) -> nn.Module:
    """时长模型与单塔使用同一网络"""
    net = cfg.net
    tab_index = pipe.sparse.index("tab_idx") if model == "mmoe_tab" else None
    encoder = Encoder(len(pipe.dense), [pipe.vocab_sizes[s] for s in pipe.sparse], net.embedding_dim, tab_index)
    if model == "single" or model in WATCH_MODELS:
        c = cfg.single
        return MMoE(encoder, n_tasks, 1, list(c.expert), list(c.tower), net.dropout)
    if model in ("mmoe", "mmoe_tab"):
        c = cfg.mmoe
        return MMoE(encoder, n_tasks, c.n_experts, list(c.expert), list(c.tower), net.dropout)
    if model == "ple":
        c = cfg.ple
        return PLE(encoder, n_tasks, c.n_shared, c.n_specific, c.level1, c.level2, list(c.tower), net.dropout)
    raise ValueError(f"未知模型：{model}")


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    embedding = sum(p.numel() for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters())
    return {"total": total, "non_embedding": total - embedding}
