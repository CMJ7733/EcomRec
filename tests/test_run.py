from __future__ import annotations

import pytest

from feedrec.config import load_config
from feedrec.eval.results import load_result, run_dir
from feedrec.features.store import feature_dir, load_manifest, write_manifest
from feedrec.quality.contracts import DataContractViolation
from feedrec.rank.run import run_one


@pytest.fixture
def run_cfg(tmp_path):
    c = load_config("smoke", [f"work_dir={tmp_path}"])
    write_manifest(c, "build0")
    return c


@pytest.fixture
def splits(feats):
    return (feats | {"test_random": feats["test_biased"]}).__getitem__


def test_test_stage_requires_model(run_cfg, pipe, splits):
    with pytest.raises(FileNotFoundError, match="stage=valid"):
        run_one(run_cfg, pipe, splits, "lgb", "long_view", 42, "test")


def test_stages_and_skip(run_cfg, pipe, splits):
    args = (run_cfg, pipe, splits, "popularity", "long_view", 42)
    path = run_dir(run_cfg, "popularity", "long_view", 42)
    run_one(*args, "valid")
    assert set(load_result(path)["metrics"]) == {"valid"}
    run_one(*args, "test")
    assert set(load_result(path)["metrics"]) == {"valid", "test_biased", "test_random"}
    before = (path / "result.json").stat().st_mtime_ns
    run_one(*args, "test")
    assert (path / "result.json").stat().st_mtime_ns == before


def test_null_labels_are_dropped(run_cfg, pipe, splits):
    run_one(run_cfg, pipe, splits, "popularity", "is_skip", 42, "valid")
    n = load_result(run_dir(run_cfg, "popularity", "is_skip", 42))["metrics"]["valid"]["n"]
    assert 0 < n == splits("valid")["is_skip"].count() < splits("valid").height


@pytest.mark.parametrize("override", [
    "features.use_user_table=false", "split.train=[2022-04-12,2022-04-24]", "single_column_tabs=[1,2]"])
def test_feature_config_change_needs_new_features(run_cfg, override):
    """消融实验不得静默复用主实验的特征"""
    other = load_config("smoke", [f"work_dir={run_cfg.work_dir}", override])
    assert feature_dir(other) != feature_dir(run_cfg)
    with pytest.raises(DataContractViolation, match="03_features"):
        load_manifest(other)


def test_rebuilt_features_invalidate_runs(run_cfg):
    before = run_dir(run_cfg, "lgb", "long_view", 42)
    write_manifest(run_cfg, "build1")
    assert run_dir(run_cfg, "lgb", "long_view", 42) != before


def test_lost_model_file_is_retrained(run_cfg, pipe, splits):
    args = (run_cfg, pipe, splits, "popularity", "long_view", 42)
    path = run_dir(run_cfg, "popularity", "long_view", 42)
    run_one(*args, "valid")
    (path / "popularity.json").unlink()
    run_one(*args, "valid")
    run_one(*args, "test")
    # 测试已完成后允许清理权重，不再重训
    (path / "popularity.json").unlink()
    run_one(*args, "valid")
    assert not (path / "popularity.json").exists()
