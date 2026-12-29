"""全库召回指标"""
from __future__ import annotations

from datetime import date
from math import log2

import polars as pl
import pytest

from feedrec.eval.bootstrap import bootstrap_diff, bootstrap_gauc, seed_diffs
from feedrec.eval.recall_metrics import (
    coverage,
    hit_table,
    ndcg_table,
    recall_ceiling,
    recall_table,
)

D = date(2022, 5, 1)


def _truth(*rows):
    return pl.DataFrame([(u, D, i) for u, i in rows], schema=["user_id", "date", "item"], orient="row")


def _recs(user, items):
    return pl.DataFrame({"user_id": user, "date": D, "item": items, "rank": range(1, len(items) + 1)})


@pytest.fixture
def hits():
    truth = _truth((1, 10), (1, 11), (1, 12), (2, 10))
    return hit_table(pl.concat([_recs(1, [90, 10, 91, 11]), _recs(2, [92])]), truth)


def test_metrics_by_hand(hits):
    assert recall_table(hits, 2)["auc"].to_list() == pytest.approx([1 / 3, 0])
    assert recall_table(hits, 4)["auc"].to_list() == pytest.approx([2 / 3, 0])
    ideal = 1 + 1 / log2(3) + 1 / log2(4)
    assert ndcg_table(hits, 4)["auc"].to_list() == pytest.approx([(1 / log2(3) + 1 / log2(5)) / ideal, 0])
    # 理想命中数不超过 k
    assert ndcg_table(hits, 2)["auc"][0] == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))


def test_query_without_recs_counts_as_zero():
    t = recall_table(hit_table(_recs(1, [10]), _truth((1, 10), (2, 10))), 5)
    assert t["auc"].to_list() == [1, 0] and t["n"].to_list() == [1, 1]


def test_ceiling_by_hand():
    truth = _truth((1, 0), *((2, i) for i in range(100)))
    assert recall_ceiling(truth, 50) == pytest.approx(0.75)


def test_coverage():
    recs = pl.concat([_recs(1, [1, 2, 3]), _recs(2, [2, 4, 5])])
    assert coverage(recs, 10, 2) == pytest.approx(0.3) and coverage(recs, 10, 3) == pytest.approx(0.5)


def test_tables_work_with_existing_bootstrap(hits):
    a, b = recall_table(hits, 4), recall_table(hits, 1)
    assert bootstrap_gauc([a], 20).mean == pytest.approx(1 / 3)
    assert bootstrap_diff([a], [b], 20).mean == pytest.approx(1 / 3) and seed_diffs([a], [b]) == pytest.approx([1 / 3])
