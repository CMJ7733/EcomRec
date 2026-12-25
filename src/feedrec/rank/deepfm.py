"""DeepFM（Guo et al., IJCAI 2017）：一阶项 + 二阶交叉 + DNN，共享嵌入"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    def __init__(
        self, dense_dim: int, vocab_sizes: Sequence[int], embedding_dim: int = 16,
        hidden: Sequence[int] = (256, 128, 64), dropout: float = 0.3,
    ) -> None:
        super().__init__()
        # 所有稀疏特征放在一张表里，用偏移区分
        offsets = torch.tensor([0, *vocab_sizes[:-1]]).cumsum(0)
        self.register_buffer("offsets", offsets, persistent=False)
        self.embedding = nn.Embedding(sum(vocab_sizes), embedding_dim)
        self.linear_sparse = nn.Embedding(sum(vocab_sizes), 1)
        self.linear_dense = nn.Linear(dense_dim, 1)
        nn.init.normal_(self.embedding.weight, std=0.01)
        nn.init.zeros_(self.linear_sparse.weight)

        layers: list[nn.Module] = []
        in_dim = dense_dim + len(vocab_sizes) * embedding_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        self.dnn = nn.Sequential(*layers, nn.Linear(in_dim, 1))

    def embed(self, sparse: torch.Tensor) -> torch.Tensor:
        """(batch, 特征数, 维度)；编号 0 表示未知，向量恒为 0"""
        return self.embedding(sparse + self.offsets) * (sparse > 0).unsqueeze(-1)

    def forward(self, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
        """返回未经 sigmoid 的 logits，形状 (batch,)"""
        emb = self.embed(sparse)
        known = (sparse > 0).unsqueeze(-1)
        first = self.linear_dense(dense) + (self.linear_sparse(sparse + self.offsets) * known).sum(1)
        second = 0.5 * (emb.sum(1) ** 2 - (emb**2).sum(1)).sum(-1, keepdim=True)
        deep = self.dnn(torch.cat([dense, emb.flatten(1)], dim=1))
        return (first + second + deep).squeeze(-1)
