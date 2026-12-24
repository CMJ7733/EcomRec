from __future__ import annotations

import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.data.split import assign_split
from feedrec.quality.contracts import (
    DataContractViolation,
    check_feature_columns,
    check_temporal_disjoint,
    require_locked,
)


def test_boundaries(log, cfg):
    d = assign_split(log, cfg).group_by("split").agg(lo=pl.col("date").min(), hi=pl.col("date").max())
    got = {r["split"]: (str(r["lo"]), str(r["hi"])) for r in d.to_dicts()}
    assert got == {
        "warmup": ("2022-04-08", "2022-04-10"), "train": ("2022-04-11", "2022-04-24"),
        "valid": ("2022-04-25", "2022-04-29"), "test": ("2022-04-30", "2022-05-08"),
    }


def test_disjoint_passes(log, cfg):
    check_temporal_disjoint(assign_split(log, cfg))


def test_overlap_raises(log, cfg):
    df = assign_split(log, cfg)
    early = df.filter(pl.col("split") == "train")["time_ms"].min()
    first_valid = pl.col("time_ms") == df.filter(pl.col("split") == "valid")["time_ms"].min()
    bad = df.with_columns(time_ms=pl.when(first_valid).then(early).otherwise("time_ms"))
    with pytest.raises(DataContractViolation):
        check_temporal_disjoint(bad)


def test_empty_split_raises(log, cfg):
    with pytest.raises(DataContractViolation, match="valid"):
        check_temporal_disjoint(assign_split(log, cfg).filter(pl.col("split") != "valid"))


@pytest.mark.parametrize("bad", ["visible_status", "play_time_ms", "is_click", "fans_user_num_range"])
def test_forbidden_feature_raises(bad):
    with pytest.raises(DataContractViolation, match=bad):
        check_feature_columns(["video_long_view_3d", bad])


def test_forbidden_feature_with_idx_suffix_raises():
    with pytest.raises(DataContractViolation):
        check_feature_columns(["user_active_degree_idx"])


def test_unlocked_config_blocks_training():
    with pytest.raises(DataContractViolation, match="审计"):
        require_locked(load_config("pure", ["split_locked=false"]))
    with pytest.raises(DataContractViolation, match="审计"):
        require_locked(load_config("pure", ["single_column_tabs=null"]))
    require_locked(load_config("smoke"))
    require_locked(load_config("smoke", ["single_column_tabs=[]"]))  # 审计可能确认没有单列 tab
