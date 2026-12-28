"""Top-K 回放的统计部分，不加载模型"""
from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from feedrec.eval.bootstrap import bootstrap_ratio_diff, topk_rate, topk_seed_rates
from feedrec.eval.replay import candidate_videos, randomness_check


def _table(rank, long_view, user=None):
    n = len(rank)
    return pl.DataFrame({"user_id": range(n) if user is None else user, "video_id": range(n), "date": 0,
                         "long_view": long_view, "rank": rank})


def _random_table(rng, n=2000):
    rank = rng.integers(1, 100, n)
    y = np.random.default_rng(0).integers(0, 2, n)  # 标签对所有种子相同
    return _table(rank, y, np.arange(n) % 300)


def test_topk_rate_by_hand():
    t = _table([1, 2, 2, 3, 9], [1, 0, 1, 1, 1], [0, 0, 1, 1, 2])
    ci = topk_rate([t], 2, 200)
    assert ci.mean == pytest.approx(2 / 3) and 0 <= ci.lo <= ci.mean <= ci.hi <= 1


def test_seeds_are_averaged_as_ratios():
    """命中数不同的种子权重相同，不能合并后再算比率"""
    a, b = _table([1, 9, 9, 9], [1, 0, 0, 0]), _table([1, 1, 1, 1], [1, 0, 0, 0])
    assert topk_seed_rates([a, b], 1) == [1.0, 0.25]
    assert topk_rate([a, b], 1, 50).mean == pytest.approx(0.625)


def test_repeated_exposures_are_all_counted():
    t = _table([1, 1, 1], [1, 1, 0], [5, 5, 5]).with_columns(video_id=7)
    assert topk_rate([t], 1, 10).mean == pytest.approx(2 / 3)


def test_ratio_diff_is_zero_for_same_ranks():
    t = [_random_table(np.random.default_rng(s)) for s in (1, 2)]
    assert bootstrap_ratio_diff(t, t, 10, 100) == (0, 0, 0)


def test_ratio_diff_mean_equals_mean_of_seed_diffs():
    """各种子命中数不同时，差值仍等于逐种子差值的平均"""
    a, b = ([_random_table(np.random.default_rng(s)) for s in seeds] for seeds in ((1, 2, 3), (4, 5, 6)))
    want = np.mean(np.subtract(topk_seed_rates(a, 7), topk_seed_rates(b, 7)))
    ci = bootstrap_ratio_diff(a, b, 7, 200)
    assert ci.mean == pytest.approx(want) and ci.lo < ci.mean < ci.hi


def test_no_hits_is_undefined():
    good, none = _table([1, 1], [1, 0]), _table([9, 9], [1, 0])
    assert math.isnan(topk_seed_rates([none], 1)[0])
    assert all(math.isnan(v) for v in topk_rate([good, none], 1, 20))
    assert all(math.isnan(v) for v in bootstrap_ratio_diff([good], [none], 1, 20))


def test_resamples_without_hits_are_dropped():
    """只有一个用户命中，多数重采样抽不到他"""
    ci = topk_rate([_table([1, *[9] * 30], [1] * 31)], 1, 300)
    assert ci == (1, 1, 1)


def test_different_exposures_cannot_be_paired():
    with pytest.raises(ValueError, match="曝光"):
        bootstrap_ratio_diff([_table([1, 1], [1, 0])], [_table([1], [1])], 1, 10)


# ---- 候选与随机性 ----


def _log(test_counts, history_counts):
    """每个视频在测试段的随机曝光次数，与 4/30 之前的普通曝光次数"""
    def rows(counts, split, rand):
        v = np.repeat(np.arange(len(counts)), counts)
        return pl.DataFrame({"video_id": v, "split": [split] * v.size, "is_rand": [rand] * v.size, "duration_ms": 1000 + v})

    return pl.concat([rows(test_counts, "test", 1), rows(history_counts, "train", 0)])


def test_randomness_check_flags_popularity_bias():
    """均匀曝光时方差均值比约为 1；按热度曝光时明显大于 1，且与历史热度相关"""
    rng = np.random.default_rng(0)
    hot = np.arange(1, 1001)
    even = randomness_check(_log(rng.poisson(50, 1000), hot))
    biased = randomness_check(_log(rng.poisson(hot / 10), hot))
    assert even["dispersion"] == pytest.approx(1, abs=0.2) and abs(even["spearman"]) < 0.1 and even["uniform"]
    assert biased["dispersion"] > 2 and biased["spearman"] > 0.9 and not biased["uniform"]


def test_randomness_check_counts_unexposed_videos():
    """一半候选从未随机曝光：丢掉它们会误以为曝光均匀"""
    counts = np.r_[np.random.default_rng(1).poisson(50, 500), np.zeros(500, int)]
    r = randomness_check(_log(counts, np.ones(1000, int)))
    assert r["dispersion"] > 2 and r["n_videos"] == 1000 and r["n_unexposed"] == 500 and not r["uniform"]


def test_conflicting_durations_raise():
    log = _log([1, 1], [1, 1])
    assert candidate_videos(log).height == 2
    with pytest.raises(ValueError, match="时长"):
        candidate_videos(pl.concat([log, log.head(1).with_columns(duration_ms=pl.lit(5, dtype=pl.Int64))]))
