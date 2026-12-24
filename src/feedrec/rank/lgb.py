"""LightGBM 排序基线。本模块不得间接导入 torch"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from omegaconf import DictConfig, OmegaConf

from feedrec.eval.rank_metrics import selection_score
from feedrec.features.pipeline import FeaturePipeline
from feedrec.utils.io import atomic_write
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

# 基数过高，且信息已由滚动统计表达
_EXCLUDED = {"user_id_idx", "video_id_idx", "author_id_idx"}


class LGBRanker:
    filename = "lgb.txt"

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline) -> None:
        self._params = OmegaConf.to_container(cfg.lgb)
        self._categorical = [c for c in pipe.sparse if c not in _EXCLUDED]
        self.features = pipe.dense + self._categorical
        self._booster: lgb.Booster | None = None

    def _dataset(self, df: pl.DataFrame, target: str, ref: lgb.Dataset | None = None) -> lgb.Dataset:
        return lgb.Dataset(
            df.select(self.features).to_numpy(), label=df[target].to_numpy(), reference=ref,
            feature_name=self.features, categorical_feature=self._categorical)

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame, target: str, seed: int) -> LGBRanker:
        params = dict(self._params)
        rounds, patience = params.pop("n_estimators"), params.pop("early_stopping_rounds")
        dtrain = self._dataset(train, target)
        y, user, day = (valid[c].to_numpy() for c in (target, "user_id", "date"))

        def feval(pred: np.ndarray, _: lgb.Dataset) -> tuple[str, float, bool]:
            """与 DeepFM 使用同一早停指标"""
            return "gauc", selection_score(y, pred, user, day), True

        self._booster = lgb.train(
            {**params, "objective": "binary", "metric": "none", "seed": seed, "verbose": -1},
            dtrain, num_boost_round=rounds, valid_sets=[self._dataset(valid, target, dtrain)], feval=feval,
            callbacks=[lgb.early_stopping(patience, verbose=False)])
        log.info(f"LightGBM {target}：最优轮数 {self._booster.best_iteration}")
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return self._booster.predict(df.select(self.features).to_numpy())

    def save(self, path: Path) -> None:
        atomic_write(path / self.filename, lambda p: self._booster.save_model(str(p)))

    def load(self, path: Path) -> LGBRanker:
        f = path / self.filename
        if not f.exists():
            raise FileNotFoundError(f"{f} 不存在，请先运行 stage=valid")
        self._booster = lgb.Booster(model_file=str(f))
        return self
