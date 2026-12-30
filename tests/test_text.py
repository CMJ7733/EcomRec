from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from feedrec.features.store import feature_dir
from feedrec.features.text import build_text_vectors, load_text, make_encoder, text_id
from feedrec.quality.contracts import DataContractViolation

N = 250  # 每块 100 个，共 3 块
LIB = pl.DataFrame({"item": range(N), "video_id": range(1000, 1000 + N)})
FIT = np.arange(0, 200)


class Spy:
    def __init__(self, tcfg):
        self._encode, self.seen = make_encoder(tcfg), []

    def __call__(self, texts):
        self.seen.append(list(texts))
        return self._encode(texts)


@pytest.fixture
def tcfg(built):
    """前 5 个视频没有文案行，第 7 个为空文案"""
    ids = range(1005, 1000 + N)
    pl.DataFrame({"video_id": ids, "text": ["" if i == 1007 else f"话题{i % 9} 作品 {i * 37 % 101}" for i in ids]}
                 ).sample(fraction=1, shuffle=True, seed=0).write_parquet(Path(built.work_dir) / "interim/captions.parquet")
    return built


def _build(tcfg, encoder=None):
    build_text_vectors(tcfg, LIB, FIT, encoder or make_encoder(tcfg))
    return load_text(tcfg)


def _dir(tcfg):
    return feature_dir(tcfg) / "text"


def test_shape_and_missing_rows(tcfg):
    v = _build(tcfg)
    assert v.shape == (N, tcfg.text.dim) and v.dtype == np.float16
    zero = np.flatnonzero(np.abs(v).sum(1) == 0).tolist()
    assert zero == [0, 1, 2, 3, 4, 7]


def test_rows_follow_the_library(tcfg):
    v, pca = _build(tcfg), np.load(_dir(tcfg) / "pca.npz")
    raw = make_encoder(tcfg)([f"话题{1123 % 9} 作品 {1123 * 37 % 101}"])
    assert v[123] == pytest.approx(((raw - pca["mean"]) @ pca["components"].T)[0], abs=1e-3)


def test_pca_sees_only_training_exposures(tcfg):
    _build(tcfg)
    before = dict(np.load(_dir(tcfg) / "pca.npz"))
    f = Path(tcfg.work_dir) / "interim/captions.parquet"
    pl.read_parquet(f).with_columns(text=pl.when(pl.col("video_id") >= 1200).then(pl.lit("完全不同的文案"))
                                    .otherwise("text")).write_parquet(f)
    old = load_text(tcfg)
    new = _build(tcfg)
    after = np.load(_dir(tcfg) / "pca.npz")
    assert all(np.array_equal(before[k], after[k]) for k in before)
    assert np.array_equal(old[:200], new[:200]) and not np.array_equal(old[200:], new[200:])


def test_resume_encodes_only_missing_chunks(tcfg):
    first, build_id = _build(tcfg), text_id(tcfg)
    parts = sorted(_dir(tcfg).glob("part-*.npy"))
    assert len(parts) == 3
    parts[1].unlink()
    (_dir(tcfg) / "manifest.json").unlink()
    before = [p.stat().st_mtime_ns for p in (parts[0], parts[2])]
    spy = Spy(tcfg)
    assert np.array_equal(_build(tcfg, spy), first) and text_id(tcfg) == build_id
    assert [len(s) for s in spy.seen] == [100]
    assert [p.stat().st_mtime_ns for p in (parts[0], parts[2])] == before
    spy.seen.clear()
    _build(tcfg, spy)
    assert spy.seen == []  # 已完成则不再编码


def test_changed_settings_discard_old_chunks(tcfg):
    _build(tcfg)
    tcfg.text.dim = 4
    with pytest.raises(DataContractViolation, match="12_text_vectors"):
        load_text(tcfg)
    assert _build(tcfg).shape == (N, 4)


def test_missing_vectors_are_reported(tcfg):
    with pytest.raises(DataContractViolation, match="12_text_vectors"):
        text_id(tcfg)
