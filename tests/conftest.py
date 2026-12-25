from __future__ import annotations

import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.data.convert import convert_raw
from feedrec.data.labels import add_labels
from feedrec.data.split import assign_split
from feedrec.data.synthetic import make_synthetic
from feedrec.features.pipeline import build_pipeline


@pytest.fixture(scope="session")
def cfg():
    """开启用户表，让管线测试覆盖全部特征；默认关闭由 test_user_table_off_by_default 检查"""
    return load_config("smoke", ["features.use_user_table=true"])


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw")
    make_synthetic(path)
    return path


@pytest.fixture(scope="session")
def interim_dir(raw_dir, tmp_path_factory):
    path = tmp_path_factory.mktemp("interim")
    convert_raw(raw_dir, path)
    return path


@pytest.fixture(scope="session")
def log(interim_dir):
    return pl.read_parquet(interim_dir / "log.parquet")


@pytest.fixture(scope="session")
def tables(log, interim_dir, cfg):
    """(带标签与切分的日志, 用户表, 视频表)"""
    df = add_labels(assign_split(log, cfg), list(cfg.single_column_tabs))
    return df, pl.read_parquet(interim_dir / "users.parquet"), pl.read_parquet(interim_dir / "videos.parquet")


@pytest.fixture(scope="session")
def pipe(tables, cfg):
    return build_pipeline(cfg, *tables)


@pytest.fixture(scope="session")
def feats(tables, pipe):
    """各切分的特征表，与 03_features.py 的输出一致"""
    df = tables[0]
    masks = {"train": ("train", 0), "valid": ("valid", 0), "test_biased": ("test", 0)}
    return {k: pipe.transform(df.filter((pl.col("split") == s) & (pl.col("is_rand") == r)))
            for k, (s, r) in masks.items()}
