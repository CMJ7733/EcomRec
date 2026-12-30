from __future__ import annotations

import hashlib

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


def test_existing_files_are_unchanged(raw_dir):
    """新增文案表时不得消耗随机数，否则所有依赖合成数据的断言都要重算"""
    files = [*(raw_dir / DATA).glob("log_*.csv"), raw_dir / "kuairand_video_categories.csv"]
    assert {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in files} == {
        "log_random_4_22_to_5_08_pure.csv": "5fa0910bf0b5ab6450d15c03d05c7cb8",
        "log_standard_4_08_to_4_21_pure.csv": "29b8eb57f69008a2d2a4b062f1e1ef8c",
        "log_standard_4_22_to_5_08_pure.csv": "38db22addedd7ab89a729377a084fe2e",
        "kuairand_video_categories.csv": "8342f6ab72653af01f0354be77303662"}
