from __future__ import annotations

import polars as pl

DATA = "KuaiRand-Pure/data"


def _log(raw_dir, kind):
    return pl.concat([pl.read_csv(p) for p in sorted((raw_dir / DATA).glob(f"log_{kind}_*.csv"))])


def test_synthetic_layout(raw_dir):
    names = {p.name for p in (raw_dir / DATA).glob("*.csv")}
    assert {
        "log_random_4_22_to_5_08_pure.csv", "log_standard_4_08_to_4_21_pure.csv",
        "log_standard_4_22_to_5_08_pure.csv", "user_features_pure.csv",
        "video_features_basic_pure.csv", "video_features_statistic_pure.csv",
    } <= names
    assert (raw_dir / "kuairand_video_categories.csv").exists()


def test_synthetic_edge_cases(raw_dir):
    std, rnd = _log(raw_dir, "standard"), _log(raw_dir, "random")
    assert std.height - std.unique().height == 5
    assert std.filter(pl.col("duration_ms") == 0).height == 3
    assert rnd["date"].min() >= 20220422 and set(rnd["is_rand"]) == {1}
    late = set(std.filter(pl.col("date") >= 20220430)["video_id"]) - set(
        std.filter(pl.col("date") < 20220430)["video_id"])
    assert len(late) >= 5
    unclicked = std.filter((pl.col("tab") == 0) & (pl.col("is_click") == 0))
    assert unclicked["play_time_ms"].max() == 0
