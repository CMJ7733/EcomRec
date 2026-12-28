"""密度比权重：用已知比例的数据检查"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.features.debias import clip_weights, effective_ratio, training_weights
from feedrec.rank.density import density_ratio


@pytest.fixture(scope="module")
def cfg():
    return load_config("smoke", ["lgb.n_estimators=400", "debias.n_folds=5"])


def _rows(rng, n, p, users=(0, 500)):
    """x=1 的概率为 p，另有一列无关噪声"""
    return pl.DataFrame({"user_id": rng.integers(*users, n), "x": (rng.random(n) < p).astype(int), "z": rng.random(n)})


def _ratio(cfg, std, rand, target):
    return density_ratio(std, rand, target, cfg, ["x", "z"], ["x"])


def _by_x(w, df):
    x = df["x"].to_numpy()
    return w[x == 1].mean(), w[x == 0].mean()


def test_recovers_known_ratio(cfg):
    """x=1 在随机流量中占 0.8、普通流量中占 0.2：权重应为 4 与 0.25"""
    rng = np.random.default_rng(0)
    std, rand = _rows(rng, 20000, 0.2), _rows(rng, 20000, 0.8)
    w, auc = _ratio(cfg, std, rand, std)
    assert _by_x(w, std) == pytest.approx((4, 0.25), rel=0.15)
    assert auc == pytest.approx(0.8, abs=0.02)


def test_identical_traffic_gives_unit_weights(cfg):
    rng = np.random.default_rng(1)
    std, rand = _rows(rng, 20000, 0.5), _rows(rng, 20000, 0.5)
    w, auc = _ratio(cfg, std, rand, std)
    assert np.abs(w - 1).mean() < 0.15 and auc == pytest.approx(0.5, abs=0.02)


def test_size_imbalance_does_not_change_weights(cfg):
    """随机样本多一倍，权重不变：已按样本量校正"""
    rng = np.random.default_rng(2)
    std, rand = _rows(rng, 15000, 0.2), _rows(rng, 30000, 0.8)
    assert _by_x(_ratio(cfg, std, rand, std)[0], std) == pytest.approx((4, 0.25), rel=0.15)


def test_perfect_separation_stays_finite(cfg):
    rng = np.random.default_rng(3)
    std, rand = _rows(rng, 5000, 0.0), _rows(rng, 5000, 1.0)
    w, _ = _ratio(cfg, std, rand, pl.concat([std, rand]))
    assert np.isfinite(w).all() and (w > 0).all()


def test_users_absent_from_finetune_days_get_weights(cfg):
    """只在 4/11–4/21 出现的用户也有有限权重"""
    rng = np.random.default_rng(4)
    std, rand = _rows(rng, 5000, 0.2), _rows(rng, 5000, 0.8)
    target = _rows(rng, 1000, 0.5, users=(1000, 1500))
    w, _ = _ratio(cfg, std, rand, target)
    assert w.shape == (1000,) and np.isfinite(w).all()
    assert _by_x(w, target)[0] > 2


def test_no_row_is_scored_by_a_model_that_saw_its_user(cfg):
    """来源只由用户决定且毫无规律：见过该用户的模型能背下来，折外 AUC 会接近 1"""
    rng = np.random.default_rng(5)
    source = rng.integers(0, 2, 400)
    user = np.repeat(np.arange(400), 30)
    df = pl.DataFrame({"user_id": user, "x": user, "z": rng.random(user.size), "r": source[user]})
    std, rand = df.filter(pl.col("r") == 0), df.filter(pl.col("r") == 1)
    _, auc = density_ratio(std, rand, std, cfg, ["x", "z"], [])
    assert 0.35 < auc < 0.65


def test_clip_keeps_mean_one_and_finite():
    w = clip_weights(np.array([0.0, 1.0, 1e4]), 5)
    assert np.isfinite(w).all() and w.mean() == pytest.approx(1)
    assert w[2] / w[1] == pytest.approx(5)
    assert clip_weights(np.array([1.0, 3.0]), None).tolist() == [0.5, 1.5]


@pytest.mark.parametrize("cap", [5, 20, None])
def test_weights_are_normalised_within_tab(cap):
    """空值即其他 tab：权重固定为 1，不受截断和归一影响"""
    raw = pl.Series([0.1, 0.2, 100.0, None, None])
    w = training_weights(raw, cap)
    assert w[:3].mean() == pytest.approx(1) and w[3:].tolist() == [1.0, 1.0]


def test_effective_ratio():
    assert effective_ratio(np.ones(10)) == pytest.approx(1)
    assert effective_ratio(np.array([1.0, 0, 0, 0])) == pytest.approx(0.25)
