"""随机流量特征：口径与主特征一致，不影响主特征指纹，过期时报错"""
from __future__ import annotations

import shutil
from datetime import date

import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.data.schema import TARGETS
from feedrec.features.debias import (
    build_debias_features,
    debias_build_id,
    debias_dir,
    density_info,
    load_debias,
    load_weights,
    weights_id,
)
from feedrec.features.pipeline import INPUT_COLUMNS
from feedrec.features.store import SPLIT_FILTERS, feature_dir, fingerprint, write_manifest
from feedrec.quality.contracts import DataContractViolation
from feedrec.rank.density import build_weights


@pytest.fixture(scope="module")
def template(tmp_path_factory, tables, pipe, interim_dir):
    """与 01、03 的输出布局相同"""
    work = tmp_path_factory.mktemp("debias")
    (work / "interim").mkdir()
    shutil.copy(interim_dir / "log.parquet", work / "interim")
    cfg = _cfg(work)
    out = feature_dir(cfg)
    pipe.save(out / "pipeline")
    for name, (split, rand) in SPLIT_FILTERS.items():
        rows = tables[0].filter((pl.col("split") == split) & (pl.col("is_rand") == rand))
        pipe.transform(rows.select(*INPUT_COLUMNS, "time_ms", *TARGETS)).write_parquet(out / f"{name}.parquet")
    write_manifest(cfg, fingerprint(out))
    return work


def _cfg(work):
    return load_config("smoke", [f"work_dir={work}", "features.use_user_table=true"])


@pytest.fixture
def built(template, tmp_path):
    shutil.copytree(template, tmp_path / "work")
    return _cfg(tmp_path / "work")


def _edit_log(cfg, **exprs):
    f = f"{cfg.work_dir}/interim/log.parquet"
    pl.read_parquet(f).with_columns(**exprs).write_parquet(f)


def test_main_fingerprint_unchanged(built):
    before = fingerprint(feature_dir(built))
    build_debias_features(built)
    assert fingerprint(feature_dir(built)) == before


def test_only_random_rows_in_the_right_days(built, tables):
    build_debias_features(built)
    days = {"train_random": (date(2022, 4, 22), date(2022, 4, 24)), "valid_random": (date(2022, 4, 25), date(2022, 4, 29))}
    for split, (lo, hi) in days.items():
        rows = tables[0].filter((pl.col("is_rand") == 1) & pl.col("date").is_between(lo, hi))
        got = load_debias(built, split)
        cols = [*INPUT_COLUMNS, "time_ms", *TARGETS]
        assert got.height > 0 and got.select(cols).equals(rows.select(cols))


def test_same_columns_as_main_features(built):
    build_debias_features(built)
    main = pl.read_parquet(feature_dir(built) / "train.parquet")
    assert load_debias(built, "train_random").schema == main.schema


def test_debias_days_limit_the_training_rows(built):
    built.debias.days = ["2022-04-23", "2022-04-24"]
    build_debias_features(built)
    assert load_debias(built, "train_random")["date"].min() == date(2022, 4, 23)


def test_random_outcomes_do_not_change_features(built, pipe):
    """翻转随机流量的全部标签，特征列必须逐位不变"""
    build_debias_features(built)
    before = load_debias(built, "valid_random")
    _edit_log(built, **{t: pl.when(pl.col("is_rand") == 1).then(1 - pl.col(t)).otherwise(t)
                        for t in ("is_click", "long_view", "is_like")})
    build_debias_features(built)
    after, cols = load_debias(built, "valid_random"), [*pipe.dense, *pipe.sparse]
    assert after.select(cols).equals(before.select(cols)) and not after["long_view"].equals(before["long_view"])


@pytest.mark.parametrize("col, value", [("video_long_view_1d", 0.01), ("cat1_idx", 1)])
def test_stale_pipeline_is_rejected(built, col, value):
    """主特征文件中的一列被改动后，重算结果对不上，必须报错"""
    f = feature_dir(built) / "train.parquet"
    df = pl.read_parquet(f)
    df.with_columns((pl.col(col) + value).cast(df.schema[col])).write_parquet(f)
    with pytest.raises(DataContractViolation, match="03_features"):
        build_debias_features(built)


def test_newer_log_is_rejected(built):
    """重跑过 01 却没重跑 03：主特征与管线彼此一致但都是旧的，也必须报错"""
    _edit_log(built, duration_ms=pl.col("duration_ms") + 1)
    with pytest.raises(DataContractViolation, match="03_features"):
        build_debias_features(built)


def test_rebuilt_main_features_invalidate_debias(built):
    build_debias_features(built)
    assert len(debias_build_id(built)) == 12
    write_manifest(built, "other")
    for read in (debias_build_id, lambda c: load_debias(c, "train_random")):
        with pytest.raises(DataContractViolation, match="07_debias_data"):
            read(built)


def test_missing_debias_is_reported(built):
    with pytest.raises(DataContractViolation, match="07_debias_data"):
        load_debias(built, "train_random")


def test_rebuild_is_identical(built):
    build_debias_features(built)
    before = debias_build_id(built)
    build_debias_features(built)
    assert debias_build_id(built) == before


def test_changed_days_need_a_rebuild(built):
    """底座训练到哪天取自配置；随机样本仍是旧日期时会重叠或漏掉几天"""
    build_debias_features(built)
    built.debias.days = ["2022-04-23", "2022-04-24"]
    with pytest.raises(DataContractViolation, match="07_debias_data"):
        load_debias(built, "train_random")


def _shifted_weights(built, pipe):
    build_debias_features(built)
    build_weights(built, pipe)
    return load_weights(built)


def test_weights_align_with_train_rows(built, pipe):
    w = _shifted_weights(built, pipe)
    tab = pl.read_parquet(feature_dir(built) / "train.parquet", columns=["tab"])["tab"]
    assert w.len() == tab.len() and (w.is_null() == (tab != built.debias.tab)).all()
    assert w.drop_nulls().is_finite().all()
    assert density_info(built)["auc"] > 0


def test_weights_are_reused_until_inputs_change(built, pipe):
    _shifted_weights(built, pipe)
    f = debias_dir(built) / "weights.parquet"
    before, key = f.stat().st_mtime_ns, weights_id(built)
    build_weights(built, pipe)
    assert f.stat().st_mtime_ns == before
    built.debias.weight_caps = [7]  # 截断在训练时才做，不影响权重文件
    assert weights_id(built) == key
    built.debias.n_folds = 3
    with pytest.raises(DataContractViolation, match="07_debias_data"):
        load_weights(built)
    build_weights(built, pipe)
    assert f.stat().st_mtime_ns != before
