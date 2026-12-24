from __future__ import annotations

import pytest

from feedrec.config import load_config
from feedrec.data.synthetic import make_synthetic


@pytest.fixture(scope="session")
def cfg():
    return load_config("smoke")


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw")
    make_synthetic(path)
    return path
