"""热度基线：视频近 3 天该目标的平滑率，不含任何个性化"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import DictConfig

from feedrec.features.pipeline import FeaturePipeline
from feedrec.utils.io import write_json


class PopularityRanker:
    filename = "popularity.json"

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline) -> None:
        self._scaler = pipe.scaler

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame, target: str, seed: int) -> PopularityRanker:
        self._col = f"video_{target}_3d"
        self._mean, self._std = self._scaler[self._col]
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        # 特征文件中是标准化后的值，还原为概率
        z = df[self._col].to_numpy().astype(np.float64)
        return np.clip(z * self._std + self._mean, 1e-7, 1 - 1e-7)

    def save(self, path: Path) -> None:
        write_json({"col": self._col, "mean": self._mean, "std": self._std}, path / self.filename)

    def load(self, path: Path) -> PopularityRanker:
        f = path / self.filename
        if not f.exists():
            raise FileNotFoundError(f"{f} 不存在，请先运行 stage=valid")
        d = json.loads(f.read_text(encoding="utf-8"))
        self._col, self._mean, self._std = d["col"], d["mean"], d["std"]
        return self
