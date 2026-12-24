from __future__ import annotations

import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.data.convert import convert_raw
from feedrec.data.synthetic import make_synthetic


@pytest.fixture(scope="session")
def cfg():
    return load_config("smoke")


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
