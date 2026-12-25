"""M2 的运行标识与联合预测文件"""
from __future__ import annotations

import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.eval.results import (
    MTL_MODELS,
    WATCH_MODELS,
    load_predictions,
    net_run_dir,
    run_hash,
    save_predictions,
)
from feedrec.features.store import write_manifest


@pytest.fixture
def mk(tmp_path):
    def f(*overrides):
        c = load_config("pure", [f"work_dir={tmp_path}", *overrides])
        write_manifest(c, "b")
        return c
    return f


def test_m1_run_hashes_unchanged(mk):
    """M1 结果已写入报告，目录名一变就会触发重训和重测"""
    c = mk()
    assert {m: run_hash(c, m) for m in ("popularity", "lgb", "deepfm")} == {
        "popularity": "200d29955025", "lgb": "6de0003c3068", "deepfm": "233b4b3f5f96"}


@pytest.mark.parametrize("override, changed", [
    ("net.lr=0.01", {*MTL_MODELS, *WATCH_MODELS}),
    ("mmoe.n_experts=3", {"mmoe", "mmoe_tab"}),
    ("single.tower=[8]", {"single", *WATCH_MODELS}),
    ("watch.n_buckets=7", set(WATCH_MODELS)),
    ("calib.min_count=1", set()),
    ("fusion.grid=[1]", set()),
])
def test_hash_covers_only_own_params(mk, override, changed):
    models = ("deepfm", *MTL_MODELS, *WATCH_MODELS)
    before = {m: run_hash(mk(), m) for m in models}
    after = mk(override)
    assert {m for m in models if run_hash(after, m) != before[m]} == changed


def test_net_run_dir_names(mk):
    c = mk()
    assert net_run_dir(c, "mmoe", 42).name.startswith("mmoe-multi-s42-")
    assert net_run_dir(c, "wt_d2q", 42).name.startswith("wt_d2q-watch-s42-")


def test_save_predictions_keeps_extra_columns(tmp_path):
    save_predictions(tmp_path, "valid", pl.DataFrame({"user_id": [1], "tab": [1], "p_is_like": [0.1]}))
    assert load_predictions(tmp_path, "valid").columns == ["user_id", "tab", "p_is_like"]
