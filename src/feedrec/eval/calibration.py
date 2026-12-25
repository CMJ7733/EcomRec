"""概率校准：Platt 与 Isotonic，按 tab 拟合；指标为 ECE 与 PCOC"""
from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class TabCalibrator:
    """正、负样本都足够的 tab 单独拟合，其余和未见过的 tab 用全体样本拟合的校准器"""

    def __init__(self, method: Literal["platt", "isotonic"], min_count: int) -> None:
        self.method, self.min_count = method, min_count

    @property
    def tabs(self) -> list[int]:
        return sorted(self._by_tab)

    def _fit_one(self, p: np.ndarray, y: np.ndarray) -> LogisticRegression | IsotonicRegression:
        if self.method == "platt":
            return LogisticRegression().fit(_logit(p)[:, None], y)
        return IsotonicRegression(out_of_bounds="clip").fit(p, y)

    def _apply(self, model: LogisticRegression | IsotonicRegression, p: np.ndarray) -> np.ndarray:
        if self.method == "platt":
            return model.predict_proba(_logit(p)[:, None])[:, 1]
        return model.predict(p)

    def fit(self, p: np.ndarray, y: np.ndarray, tab: np.ndarray) -> TabCalibrator:
        self._global = self._fit_one(p, y)
        self._by_tab = {}
        for t in np.unique(tab).tolist():
            m = tab == t
            if np.bincount(y[m], minlength=2).min() >= self.min_count:
                self._by_tab[t] = self._fit_one(p[m], y[m])
        return self

    def predict(self, p: np.ndarray, tab: np.ndarray) -> np.ndarray:
        out = self._apply(self._global, p)
        for t, model in self._by_tab.items():
            if (m := tab == t).any():
                out[m] = self._apply(model, p[m])
        return out


def ece(y: np.ndarray, p: np.ndarray, n_bins: int) -> float:
    """等频分桶的期望校准误差。点赞正样本率不到 2%，等宽分桶几乎全落在一个桶里。

    按分位点取边界，同分样本必在同一个桶，结果与行序无关。
    """
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    bucket = np.searchsorted(edges, p, side="right")
    return float(np.abs(np.bincount(bucket, y) - np.bincount(bucket, p)).sum() / len(y))


def pcoc(y: np.ndarray, p: np.ndarray) -> float:
    """平均预测 / 平均标签；大于 1 为高估。没有正样本时无定义"""
    return float(np.mean(p) / np.mean(y)) if np.any(y) else float("nan")
