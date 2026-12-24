from __future__ import annotations

import pytest

from feedrec.config import load_config
from feedrec.eval.results import load_result, run_dir
from feedrec.rank.run import run_one


@pytest.fixture
def run_cfg(tmp_path):
    return load_config("smoke", [f"work_dir={tmp_path}"])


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
