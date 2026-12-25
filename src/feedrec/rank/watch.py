"""D2Q（Zhan et al., KDD 2022）的标签变换：播放时长 ↔ 同时长视频中的分位。不依赖 torch"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from feedrec.utils.io import write_json

_STEPS = 1000


class D2QTransform:
    """只应在训练期样本上拟合"""

    def __init__(self, n_buckets: int) -> None:
        self.n_buckets = n_buckets

    def fit(self, play_ms: np.ndarray, duration_ms: np.ndarray) -> D2QTransform:
        # method="higher" 使边界取自真实时长，再去掉等于最小值的边界，保证没有空桶
        inner = np.linspace(0, 1, self.n_buckets + 1)[1:-1]
        edges = np.unique(np.quantile(duration_ms, inner, method="higher"))
        self._edges = edges[edges > np.min(duration_ms)].astype(np.float64)
        bucket = self._bucket(duration_ms)
        steps = np.linspace(0, 1, _STEPS + 1)
        self._grid = np.stack([np.quantile(play_ms[bucket == b], steps) for b in range(self._edges.size + 1)])
        return self

    def _bucket(self, duration_ms: np.ndarray) -> np.ndarray:
        return np.searchsorted(self._edges, duration_ms, side="right")

    def to_quantile(self, play_ms: np.ndarray, duration_ms: np.ndarray) -> np.ndarray:
        """并列取中点，否则大量播放为 0 的样本会全部落在桶的一端"""
        bucket, out = self._bucket(duration_ms), np.empty(len(play_ms))
        for b, grid in enumerate(self._grid):
            m = bucket == b
            rank = np.searchsorted(grid, play_ms[m], "left") + np.searchsorted(grid, play_ms[m], "right") - 1
            out[m] = np.clip(rank / 2 / _STEPS, 0, 1)
        return out

    def to_ms(self, q: np.ndarray, duration_ms: np.ndarray) -> np.ndarray:
        bucket, out = self._bucket(duration_ms), np.empty(len(q))
        steps = np.linspace(0, 1, _STEPS + 1)
        for b, grid in enumerate(self._grid):
            m = bucket == b
            out[m] = np.interp(q[m], steps, grid)
        return out

    def save(self, path: Path) -> None:
        write_json({"n_buckets": self.n_buckets, "edges": self._edges.tolist(), "grid": self._grid.tolist()}, path)

    @classmethod
    def load(cls, path: Path) -> D2QTransform:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(d["n_buckets"])
        obj._edges, obj._grid = np.array(d["edges"], dtype=np.float64), np.array(d["grid"])
        return obj
