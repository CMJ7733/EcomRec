from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from feedrec.eval.rank_metrics import (
    compute_auc,
    compute_logloss,
    gauc,
    selection_score,
    user_day_auc,
    valid_user_ratio,
)


@pytest.mark.parametrize("y", [[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
def test_all_ties_is_half(y):
    assert gauc(user_day_auc(np.array(y), np.full(5, 0.5), np.zeros(5, int), np.zeros(5, int))) == 0.5


def test_matches_sklearn_per_user():
    rng = np.random.default_rng(0)
    u = np.repeat(np.arange(20), 30)
    y, s = rng.integers(0, 2, u.size), rng.integers(0, 5, u.size) / 5
    for r in user_day_auc(y, s, u, np.zeros_like(u)).to_dicts():
        m = u == r["user_id"]
        assert r["auc"] == pytest.approx(roc_auc_score(y[m], s[m]))
        assert r["n"] == 30


def test_single_class_users_excluded_and_empty_is_nan():
    t = user_day_auc(np.array([1, 1, 0, 0]), np.arange(4.0), np.array([1, 1, 2, 2]), np.zeros(4, int))
    assert t.height == 0 and math.isnan(gauc(t))
    assert math.isnan(compute_auc(np.ones(3), np.arange(3.0)))


def test_logloss_single_class_is_finite():
    assert compute_logloss(np.ones(3), np.full(3, 0.5)) == pytest.approx(math.log(2))


def test_weights_differ():
    y = np.array([1] + [0] * 9 + [1, 0])
    s = np.array([1.0] + [0.0] * 9 + [0.0, 1.0])
    t = user_day_auc(y, s, np.array([0] * 10 + [1] * 2), np.zeros(12, int))
    assert gauc(t, "imp") == pytest.approx(10 / 12)
    assert gauc(t, "group") == pytest.approx(0.5)


def test_valid_user_ratio():
    assert valid_user_ratio(np.array([1, 0, 1, 0]), np.array([1, 1, 2, 2]), np.array([1, 1, 1, 2])) == 0.5


def test_user_history_feature_is_not_penalised():
    """用户历史率每天变化。跨天比较时，即使标签毫无规律，它也会与标签系统性反向；按用户×天分组则恰为 0.5"""
    rng = np.random.default_rng(0)
    users, days = 2000, 5
    y = rng.integers(0, 2, (users, days, 2))
    past = np.concatenate([np.zeros((users, 1)), y.sum(2).cumsum(1)[:, :-1]], axis=1)
    rate = (past + 1) / (np.arange(days) * 2 + 2)
    s = np.repeat(rate[:, :, None], 2, axis=2).ravel()
    u, d = np.repeat(np.arange(users), days * 2), np.tile(np.repeat(np.arange(days), 2), users)
    assert gauc(user_day_auc(y.ravel(), s, u, d)) == 0.5
    assert gauc(user_day_auc(y.ravel(), s, u, np.zeros_like(d))) < 0.45  # 只按用户分组时的偏差


def test_selection_score_falls_back_to_auc():
    y, s = np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.8, 0.2])
    lonely = np.arange(4)
    assert selection_score(y, s, lonely, np.zeros(4, int)) == 1.0
    assert selection_score(np.ones(4), s, lonely, np.zeros(4, int)) == 0.0
