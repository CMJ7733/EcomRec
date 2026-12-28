from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from feedrec.eval.bootstrap import bootstrap_diff, bootstrap_gauc, same_sign, seed_diffs
from feedrec.eval.rank_metrics import gauc


def _table(auc, n=None):
    auc = np.asarray(auc, float)
    return pl.DataFrame({"user_id": np.arange(auc.size), "date": 0, "auc": auc,
                         "n": np.full(auc.size, 10) if n is None else n})


@pytest.fixture
def t():
    rng = np.random.default_rng(0)
    return _table(rng.uniform(0.4, 0.9, 400), rng.integers(2, 50, 400))


def test_diff_of_identical_models_is_zero(t):
    assert bootstrap_diff([t], [t], 200) == (0.0, 0.0, 0.0)


def test_ci_reproducible_and_contains_mean(t):
    a = bootstrap_gauc([t, t], 500)
    assert a == bootstrap_gauc([t, t], 500)
    assert a.mean == pytest.approx(gauc(t)) and a.lo < a.mean < a.hi


def test_ci_width_matches_theory():
    auc = np.random.default_rng(1).normal(0.6, 0.1, 2000)
    ci = bootstrap_gauc([_table(auc)], 1000)
    assert ci.hi - ci.lo == pytest.approx(2 * 1.96 * 0.1 / math.sqrt(2000), rel=0.15)


def test_diff_is_paired(t):
    """每个用户都恰好好 0.01 时，配对差值的区间应几乎为零宽"""
    better = t.with_columns(pl.col("auc") + 0.01)
    d = bootstrap_diff([better.sample(fraction=1, shuffle=True, seed=1)], [t], 200)
    assert d.lo == pytest.approx(0.01) and d.hi == pytest.approx(0.01)


def test_diff_requires_same_users(t):
    with pytest.raises(ValueError, match="用户"):
        bootstrap_diff([t], [t[1:]], 10)


def test_empty_is_nan():
    assert all(math.isnan(v) for v in bootstrap_gauc([_table([])], 10))


def test_days_of_one_user_are_resampled_together():
    """同一用户的多天不独立：把每行复制成 5 天后，区间宽度不应变窄"""
    base = _table(np.random.default_rng(1).normal(0.6, 0.1, 300))
    many = pl.concat([base.with_columns(date=pl.lit(d, dtype=pl.Int32)) for d in range(5)])
    a, b = bootstrap_gauc([base], 2000), bootstrap_gauc([many], 2000)
    assert b.hi - b.lo == pytest.approx(a.hi - a.lo, rel=0.1)


def test_seed_diffs_are_per_seed(t):
    up, down = t.with_columns(pl.col("auc") + 0.1), t.with_columns(pl.col("auc") - 0.1)
    assert seed_diffs([up, down], [t, t]) == pytest.approx([0.1, -0.1])


@pytest.mark.parametrize("diffs, want", [
    ([0.1, 0.2], True), ([-0.1, -0.2], True), ([0.1, -0.1], False), ([0.1, 0.0], False), ([0.0, -0.1], False)])
def test_same_sign_is_strict(diffs, want):
    assert same_sign(diffs) is want
