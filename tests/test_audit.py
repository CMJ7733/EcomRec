from __future__ import annotations

import json
from datetime import date

import polars as pl
import pytest

from feedrec.data.audit import render_audit, run_audit


@pytest.fixture(scope="module")
def result(log, cfg):
    return run_audit(log, cfg, min_rows=100)


def test_audit_detects_tabs_and_covers_days(result):
    assert result["detected_single_tabs"] == [1]
    assert len({r["date"] for r in result["daily"]}) == 31
    assert result["temporal_disjoint"] is True


def test_coverage_matches_manual(result, log):
    test = log.filter((pl.col("date") >= date(2022, 4, 30)) & (pl.col("is_rand") == 0))
    groups = test.group_by("user_id", "date").agg(m=pl.col("long_view").mean())
    valid = groups.filter((pl.col("m") > 0) & (pl.col("m") < 1))["user_id"].n_unique()
    want = valid / test["user_id"].n_unique()
    row = next(r for r in result["coverage"]
               if r["split"] == "test" and r["is_rand"] == 0 and r["target"] == "long_view")
    assert row["gauc_user_ratio"] == pytest.approx(want)
    assert row["impressions"] == test.height


def test_tab_detection_ignores_test_period(log, cfg, result):
    flipped = log.with_columns(
        is_click=pl.when(pl.col("date") >= date(2022, 4, 25)).then(1 - pl.col("is_click"))
        .otherwise("is_click"))
    assert run_audit(flipped, cfg, min_rows=100)["detected_single_tabs"] == [1]


def test_serializable_and_rendered(result):
    json.dumps(result)
    md = render_audit(result | {"cleaning": {"duplicates": 5, "date_mismatch": 2}})
    assert "date_mismatch" in md
    assert "gauc_user_ratio" not in md and "可计算 GAUC 的用户占比" in md
