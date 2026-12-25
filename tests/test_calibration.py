"""分 tab 校准、ECE 与 PCOC"""
from __future__ import annotations

import math

import numpy as np
import pytest

from feedrec.eval.calibration import TabCalibrator, ece, pcoc


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _data(n, seed, tabs=(0, 1)):
    """tab 1 的 logit 为 2z+1，tab 0 为 z-1，都偏离真实概率 sigmoid(z)"""
    rng = np.random.default_rng(seed)
    tab, z = rng.choice(tabs, n), rng.normal(-1, 1, n)
    y = (rng.random(n) < _sigmoid(z)).astype(int)
    return np.where(tab == 1, _sigmoid(2 * z + 1), _sigmoid(z - 1)), y, tab


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrates_each_tab(method):
    c = TabCalibrator(method, 200).fit(*_data(40_000, 0))
    p, y, tab = _data(40_000, 1)
    assert ece(y, p, 20) > 0.1 and ece(y, c.predict(p, tab), 20) < 0.03
    assert abs(pcoc(y, c.predict(p, tab)) - 1) < 0.05


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_rare_and_unseen_tabs_use_global(method):
    p, y, tab = _data(8000, 0)
    rare = np.flatnonzero(y == 1)[:50]
    tab[rare] = 2  # 只有 50 个正样本，没有负样本
    c = TabCalibrator(method, 200).fit(p, y, tab)
    assert c.tabs == [0, 1]
    got = c.predict(p, np.full(p.size, 2))
    np.testing.assert_array_equal(got, c.predict(p, np.full(p.size, 9)))
    assert np.isfinite(got).all()


def test_ece_pcoc_known_values():
    y, p = np.array([0, 0, 1, 1]), np.array([.1, .3, .6, .8])
    assert ece(y, p, 2) == pytest.approx(0.25)
    assert pcoc(y, p) == pytest.approx(0.9)
    assert math.isnan(pcoc(np.zeros(4), p))


def test_ece_ignores_row_order():
    """Isotonic 会产生大量 0.0；同分样本若被拆进不同的桶，结果会随行序变化"""
    rng = np.random.default_rng(0)
    p = np.where(rng.random(20_000) < 0.6, 0.0, rng.uniform(0, 0.1, 20_000))
    y = (rng.random(20_000) < p * 0.8 + 0.004).astype(int)
    orders = [np.arange(20_000), np.argsort(y), *(rng.permutation(20_000) for _ in range(10))]
    values = [ece(y[i], p[i], 20) for i in orders]
    assert max(values) - min(values) < 1e-12
