from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from feedrec.eval.rank_metrics import (
    compute_auc,
    compute_logloss,
    gauc,
    per_user_auc,
    valid_user_ratio,
)


@pytest.mark.parametrize("y", [[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
def test_all_ties_is_half(y):
    assert gauc(per_user_auc(np.array(y), np.full(5, 0.5), np.zeros(5, int))) == 0.5


def test_matches_sklearn_per_user():
    rng = np.random.default_rng(0)
    u = np.repeat(np.arange(20), 30)
    y, s = rng.integers(0, 2, u.size), rng.integers(0, 5, u.size) / 5
    for r in per_user_auc(y, s, u).to_dicts():
        m = u == r["user_id"]
        assert r["auc"] == pytest.approx(roc_auc_score(y[m], s[m]))
        assert r["n"] == 30


def test_single_class_users_excluded_and_empty_is_nan():
    t = per_user_auc(np.array([1, 1, 0, 0]), np.arange(4.0), np.array([1, 1, 2, 2]))
    assert t.height == 0 and math.isnan(gauc(t))
    assert math.isnan(compute_auc(np.ones(3), np.arange(3.0)))


def test_logloss_single_class_is_finite():
    assert compute_logloss(np.ones(3), np.full(3, 0.5)) == pytest.approx(math.log(2))


def test_weights_differ():
    y = np.array([1] + [0] * 9 + [1, 0])
    s = np.array([1.0] + [0.0] * 9 + [0.0, 1.0])
    t = per_user_auc(y, s, np.array([0] * 10 + [1] * 2))
    assert gauc(t, "imp") == pytest.approx(10 / 12)
    assert gauc(t, "user") == pytest.approx(0.5)


def test_valid_user_ratio():
    assert valid_user_ratio(np.array([1, 0, 1, 1]), np.array([1, 1, 2, 2])) == 0.5
