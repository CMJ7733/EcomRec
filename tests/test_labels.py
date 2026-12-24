from __future__ import annotations

import polars as pl

from feedrec.data.labels import add_labels, detect_single_column_tabs


def test_detects_only_single_column(log):
    assert detect_single_column_tabs(log, min_rows=100) == [1]


def test_noisy_click_rule_still_detected():
    """真实数据中单列 tab 约 3% 的点击播放很短，不满足有效播放公式，但未点击的曝光几乎都有播放"""
    single = pl.DataFrame({"tab": 1, "is_click": [1] * 50 + [0] * 50,
                           "play_time_ms": [0] * 3 + [9000] * 47 + [2000] * 45 + [0] * 5, "duration_ms": 30000})
    double = pl.DataFrame({"tab": 0, "is_click": [1] * 50 + [0] * 50,
                           "play_time_ms": [9000] * 50 + [0] * 50, "duration_ms": 30000})
    assert detect_single_column_tabs(pl.concat([single, double]), min_rows=100) == [1]


def test_small_tabs_are_not_judged(log):
    assert detect_single_column_tabs(log, min_rows=10**9) == []


def test_skip_label():
    cases = [
        # tab, is_click, is_hate, play_time_ms, duration_ms, 期望
        (1, 0, 0, 1000, 10000, 1),     # 单列秒滑
        (1, 1, 0, 9000, 10000, 0),     # 单列正常观看
        (0, 0, 0, 0, 10000, None),     # 双列未点击：无定义
        (0, 1, 0, 1000, 10000, 1),     # 双列点击后秒退
        (1, 0, 0, 1000, 4000, None),   # 视频短于 5 秒：无定义
        (0, 0, 1, 0, 10000, 1),        # 点踩一律为正
    ]
    cols = ["tab", "is_click", "is_hate", "play_time_ms", "duration_ms", "want"]
    df = pl.DataFrame(cases, schema=cols, orient="row")
    assert add_labels(df, [1])["is_skip"].to_list() == df["want"].to_list()
