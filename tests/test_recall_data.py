from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest
from conftest import work_cfg

from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir
from feedrec.quality.contracts import DataContractViolation
from feedrec.recall.data import Corpus, check_recs, cold_random_recall, day_number, make_corpus

D = date(2022, 4, 30)
HEAT, FRESH = [1, 5, 20], [2, 8, 31]


def _corpus(rows, upload, lo=D, hi=D):
    """rows：(用户, 视频, 日期, 长播, 随机)；upload：{视频: 上传日期}"""
    log = pl.DataFrame(rows, schema=["user_id", "video_id", "date", "long_view", "is_rand"], orient="row").with_columns(
        time_ms=pl.int_range(pl.len()), duration_ms=pl.lit(5000))
    library = pl.DataFrame({"video_id": sorted(upload), "upload_dt": [upload[v] for v in sorted(upload)]},
                           schema_overrides={"upload_dt": pl.Date}).with_row_index("item").cast({"item": pl.Int64})
    return make_corpus(log, library, lo, hi, HEAT, FRESH)


def _apr(d):
    return date(2022, 4, d)


@pytest.fixture(scope="module")
def corpus(feature_work):
    cfg = work_cfg(feature_work)
    return Corpus.build(cfg, FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False), "test")


def test_library_is_sorted_and_covers_the_log(corpus):
    lib = corpus.library
    assert lib["video_id"].is_sorted() and lib["item"].to_list() == list(range(lib.height))
    assert lib["video_id_idx"].null_count() == 0 and lib["log_duration"].is_finite().all()
    assert corpus.truth["item"].null_count() == 0


def test_truth_buckets():
    c = _corpus([(2, 1, _apr(20), 0, 0)] * 5 + [(1, v, D, 1, 0) for v in (1, 2, 3)],
                {1: _apr(28), 2: _apr(29), 3: None})
    assert c.truth.select("item", "heat", "fresh").rows() == [(0, 2, 1), (1, 0, 0), (2, 0, -1)]
    assert c.queries.rows() == [(1, D)]


def test_future_upload_is_not_available():
    c = _corpus([(1, 1, D, 1, 0)], {1: D})
    assert c.avail_day[0] == day_number(D)
    early = _corpus([(1, 1, D, 1, 0)], {1: date(2022, 5, 3)})  # 上传日晚于首次曝光：以首次曝光次日为准
    assert early.avail_day[0] == day_number(D) + 1


def test_missing_upload_date_needs_a_past_exposure():
    c = _corpus([(2, 1, _apr(27), 0, 0), (1, 1, D, 1, 0)], {1: None})
    assert c.avail_day[0] == day_number(_apr(28))


def test_unavailable_truth_stays_in_the_denominator():
    c = _corpus([(1, 1, D, 1, 0), (1, 2, D, 1, 0)], {1: None, 2: _apr(1)})
    assert c.truth.height == 2 and (c.avail_day[c.truth["item"].to_numpy()] > day_number(D)).tolist() == [True, False]


def test_blocked_includes_random_and_excludes_same_day():
    c = _corpus([(1, 1, _apr(20), 0, 0), (1, 2, _apr(29), 0, 1), (1, 3, D, 1, 0), (2, 3, _apr(20), 0, 0)],
                dict.fromkeys((1, 2, 3), _apr(1)))
    assert sorted(c.blocked(1, day_number(D))) == [0, 1]
    assert sorted(c.blocked(1, day_number(_apr(21)))) == [0]
    assert c.blocked(99, day_number(D)).size == 0


def _recs(items, day=D):
    return pl.DataFrame({"user_id": 1, "date": day, "item": items, "rank": range(1, len(items) + 1)})


def test_check_recs_rejects_seen_unavailable_and_duplicates():
    c = _corpus([(1, 1, _apr(20), 0, 0), (1, 2, D, 1, 0), (2, 3, D, 1, 0)], {1: _apr(1), 2: _apr(1), 3: date(2022, 5, 2)})
    check_recs(_recs([1]), c)
    for bad, word in (([0], "看过"), ([2], "可用"), ([1, 1], "重复")):
        with pytest.raises(DataContractViolation, match=word):
            check_recs(_recs(bad), c)
    with pytest.raises(DataContractViolation, match="重复"):
        check_recs(_recs([1]).vstack(_recs([1]).with_columns(item=pl.lit(1, dtype=pl.Int64))), c)


def test_positives_are_standard_only_and_sorted(corpus, tables):
    log = tables[0]
    want = log.filter((pl.col("is_rand") == 0) & (pl.col("long_view") == 1)).height
    assert corpus.positives.height == want
    assert corpus.positives.equals(corpus.positives.sort("user_id", "time_ms", "item"))


def test_cold_random_recall_matches_simulation():
    """10 个从未曝光的视频，其中 3 个是真实长播；另有 1 个热视频的真实长播。随机推荐 4 个"""
    rows = [(2, 99, _apr(20), 0, 0), (1, 99, D, 1, 0)] + [(1, v, D, 1, 0) for v in range(3)]
    rows += [(2, v, D, 0, 0) for v in range(3, 10)]
    c = _corpus(rows, dict.fromkeys([*range(10), 99], _apr(1)))
    rng = np.random.default_rng(0)
    sim = [(rng.choice(10, 4, replace=False) < 3).sum() / 4 for _ in range(2000)]
    assert cold_random_recall(c, 4) == pytest.approx(np.mean(sim), abs=3 * np.std(sim) / 2000**0.5)
    assert cold_random_recall(c, 4) == pytest.approx(0.4 * 3 / 4)
