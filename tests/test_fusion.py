"""多目标分融合"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from feedrec.eval.fusion import (
    ROUTES,
    candidate_weights,
    composite,
    fuse,
    route_gaucs,
    search_weights,
)


def _pred(seed=0, n=4000):
    """只有长播的概率有信息，其余各路是噪声"""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    probs = {f"p_{t}": rng.uniform(0.1, 0.9, n) for t in ROUTES} | {"p_long_view": 1 / (1 + np.exp(-z))}
    good = (z + rng.normal(size=n) > 0).astype(int)
    skip = pl.Series(1 - good).to_frame("s").select(pl.when(pl.arange(0, n) % 10 > 0).then("s"))["s"]
    return pl.DataFrame({"user_id": rng.integers(0, 300, n), "date": 0, "is_click": good, "long_view": good,
                         "is_like": good, "is_skip": skip, **probs})


def test_fuse_penalizes_skip():
    probs = {t: np.array([0.5, 0.5]) for t in ROUTES} | {"is_skip": np.array([0.2, 0.8])}
    s = fuse(probs, (1, 1, 1, 1))
    assert s[0] > s[1]


def test_fuse_is_finite_at_zero_and_one():
    assert np.isfinite(fuse({t: np.array([0.0, 1.0]) for t in ROUTES}, (1, 1, 1, 1))).all()


def test_grid_has_no_equivalent_weights():
    w = candidate_weights([0, 0.5, 1, 2])
    assert len(w) == 175 and (0, 0, 0, 0) not in w


def test_route_gaucs_flip_skip_and_drop_nulls():
    pred = _pred()
    g = route_gaucs(pred["p_long_view"].to_numpy(), pred)
    assert set(g) == {"is_click", "long_view", "is_like", "not_skip"} and g["not_skip"] > 0.7
    assert composite(g) == pytest.approx((g["is_click"] + g["long_view"] + g["not_skip"]) / 3)


def test_search_recovers_informative_route():
    weights, best = search_weights([_pred(0), _pred(1)], [0, 1])
    assert best == "long_view" and weights[ROUTES.index("long_view")] > 0
