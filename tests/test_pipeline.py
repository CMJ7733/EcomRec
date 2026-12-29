from __future__ import annotations

from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from feedrec.config import load_config
from feedrec.features.pipeline import INPUT_COLUMNS, ITEM_SPARSE, FeaturePipeline, build_pipeline
from feedrec.features.store import feature_dir
from feedrec.quality.contracts import (
    DataContractViolation,
    check_feature_columns,
    check_parity,
    check_rolling_integrity,
)

TEST_START = date(2022, 4, 30)


@pytest.fixture(scope="module")
def test_rows(tables):
    return tables[0].filter((pl.col("split") == "test") & (pl.col("is_rand") == 0))


@pytest.fixture(scope="module")
def new_video_row(tables, test_rows):
    seen = tables[0].filter(pl.col("split") != "test")["video_id"].unique()
    return test_rows.filter(~pl.col("video_id").is_in(seen.implode()))[:1]


def test_no_nulls_and_in_range(pipe, test_rows):
    out = pipe.transform(test_rows)
    assert out.height == test_rows.height
    assert sum(out.select(pipe.dense + pipe.sparse).null_count().row(0)) == 0
    assert out.select(pl.all_horizontal(pl.col(pipe.dense).is_finite().all())).item()
    for c in pipe.sparse:
        assert 0 <= out[c].min() and out[c].max() < pipe.vocab_sizes[c], c


def test_no_calendar_proxy(pipe):
    """KuaiRand-Pure 的视频全部上传于 4/09–4/11，发布天数等价于日期，训练与测试取值不重叠"""
    assert "log_age" not in pipe.dense


def test_row_order_and_passthrough(pipe, test_rows):
    shuffled = test_rows.sample(fraction=1.0, shuffle=True, seed=3)
    assert_frame_equal(pipe.transform(shuffled).select(test_rows.columns), shuffled)


def test_unseen_video_is_hashed(pipe, new_video_row):
    out = pipe.transform(new_video_row)
    assert out["video_id_idx"][0] > pipe.vocab_len("video_id")


def test_rare_video_is_hashed(cfg, tables, test_rows):
    train = tables[0].filter((pl.col("split") == "train") & (pl.col("is_rand") == 0))
    counts = train["video_id"].value_counts()
    cut = int(counts["count"].median())
    p = build_pipeline(load_config("smoke", [f"features.min_freq={cut}"]), *tables)
    assert p.vocab_len("video_id") == counts.filter(pl.col("count") >= cut).height


def test_unseen_values_are_unknown(pipe, test_rows):
    row = test_rows[:1].with_columns(
        tab=pl.lit(99, dtype=pl.Int64), user_id=pl.lit(10**9), video_id=pl.lit(10**9))
    out = pipe.transform(row)
    assert out["tab_idx"][0] == out["user_id_idx"][0] == out["author_id_idx"][0] == 0
    assert sum(out.select(pipe.dense + pipe.sparse).null_count().row(0)) == 0


def test_single_row_equals_batch(pipe, test_rows):
    """离线批量与在线单行必须一致；在线只有请求时已知的列"""
    rows = test_rows.select(INPUT_COLUMNS)
    batch = pipe.transform(rows)
    for i in (0, 7, 42):
        assert_frame_equal(pipe.transform(rows[i]), batch[i])


def test_future_labels_do_not_change_features(cfg, pipe, tables, test_rows):
    df, users, videos = tables
    future = pl.col("date") >= TEST_START
    flipped = df.with_columns(
        pl.when(future).then(1 - pl.col(c)).otherwise(c).alias(c)
        for c in ("is_click", "long_view", "is_like", "is_skip"))
    day_one = test_rows.filter(pl.col("date") == TEST_START).select(INPUT_COLUMNS)
    other = build_pipeline(cfg, flipped, users, videos)
    assert_frame_equal(other.transform(day_one), pipe.transform(day_one))


def test_fit_rejects_future_rows(cfg, tables):
    df, users, videos = tables
    with pytest.raises(DataContractViolation, match="valid"):
        FeaturePipeline(cfg).fit(df.filter(pl.col("is_rand") == 0), users, videos)


def test_random_traffic_not_in_state(pipe, tables):
    with pytest.raises(DataContractViolation, match="随机"):
        pipe.update_state(tables[0])


def test_save_load_roundtrip(pipe, test_rows, tmp_path):
    pipe.save(tmp_path)
    loaded = FeaturePipeline.load(tmp_path)
    assert loaded.vocab_sizes == pipe.vocab_sizes
    assert_frame_equal(loaded.transform(test_rows), pipe.transform(test_rows))


def test_user_table_off_by_default(tables):
    p = build_pipeline(load_config("smoke"), *tables)
    names = p.dense + p.sparse
    assert "log_register_days" not in names and not any(n.startswith("onehot_feat") for n in names)
    assert "user_long_view_3d" in names


def test_contracts_pass_and_catch(pipe, tables, test_rows):
    std = tables[0].filter(pl.col("is_rand") == 0)
    check_feature_columns(pipe.dense + pipe.sparse)
    check_parity(pipe, test_rows[:5])
    check_rolling_integrity(pipe, std, test_rows.sample(20, seed=0))
    tampered = std.with_columns(long_view=1 - pl.col("long_view"))
    with pytest.raises(DataContractViolation, match="滚动"):
        check_rolling_integrity(pipe, tampered, test_rows.sample(20, seed=0))


def test_encode_items_matches_transform(pipe, test_rows):
    items = pipe.encode_items(test_rows.select("video_id", "duration_ms"))
    assert items.columns == [f"{c}_idx" for c in ITEM_SPARSE]
    assert_frame_equal(items, pipe.transform(test_rows).select(items.columns))


def test_load_without_tables_encodes_but_refuses_transform(pipe, test_rows, tmp_path):
    pipe.save(tmp_path)
    light = FeaturePipeline.load(tmp_path, tables=False)
    rows = test_rows.select("video_id", "duration_ms")
    assert_frame_equal(light.encode_items(rows), pipe.encode_items(rows))
    with pytest.raises(DataContractViolation, match="滚动统计"):
        light.transform(test_rows)


def test_pure_feature_dir_name_is_locked():
    """目录名一变，M1–M3 的特征与全部运行都会失效"""
    assert feature_dir(load_config("pure")).name == "52913eff674c"


def test_1k_profile_does_not_share_features_with_pure():
    cfg = load_config("1k")
    assert cfg.dataset == "KuaiRand-1K" and cfg.features.hash_buckets == 65536
    assert feature_dir(cfg) != feature_dir(load_config("pure"))
