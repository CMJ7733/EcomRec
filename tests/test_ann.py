"""Faiss 与精确检索的对比。单独一个进程运行，不与 torch、LightGBM、sklearn 同进程"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from omegaconf import OmegaConf

from feedrec.recall.ann import bench_ann, build_flat, build_hnsw, overlap, run_ann, search

CFG = OmegaConf.create({"m": 16, "ef_construction": 60, "ef_search": [50, 400], "n_latency": 20})


def _vectors(n, dim=16, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_flat_equals_numpy_topk():
    items, queries = _vectors(500), _vectors(7, seed=1)
    want = np.argsort(-(queries @ items.T), axis=1)[:, :10]
    assert np.array_equal(search(build_flat(items), queries, 10), want)


def test_overlap_ignores_missing_results():
    assert overlap(np.array([[0, 1]]), np.array([[0, -1]])) == 0.5
    assert overlap(np.array([[0, 1], [2, 3]]), np.array([[1, 0], [-1, -1]])) == 0.5
    # 不足 K 个时，-1 不能与精确结果里的缺位互相命中
    assert overlap(np.array([[0, -1]]), np.array([[0, -1]])) == 0.5


def test_higher_ef_search_is_not_worse():
    items, queries = _vectors(20_000), _vectors(50, seed=1)
    exact, index = search(build_flat(items), queries, 50), build_hnsw(items, CFG)
    got = [overlap(exact, search(index, queries, 50, ef_search=ef)) for ef in (50, 400)]
    assert got[1] >= got[0] - 0.01 and got[1] > 0.95


def test_bench_reports_finite_numbers():
    r = bench_ann(_vectors(2000).astype(np.float16), _vectors(30, seed=1).astype(np.float16), 50, CFG)
    assert [row["index"] for row in r["rows"]] == ["Flat", "HNSW ef=50", "HNSW ef=400"]
    for row in r["rows"]:
        assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("build_s", "size_mb", "overlap", "p50_ms", "p99_ms"))
        assert row["p50_ms"] <= row["p99_ms"]
    assert r["rows"][0]["overlap"] == 1 and r["n_items"] == 2000 and r["faiss"] and r["cpu"] and r["build_threads"] >= 1


def test_ef_search_must_reach_k():
    with pytest.raises(ValueError, match="ef_search"):
        bench_ann(_vectors(100), _vectors(3), 60, CFG)


def test_run_skips_only_when_the_source_is_the_same(tmp_path):
    src = tmp_path / "rc_tt-recall-s42-abc"
    src.mkdir()
    np.save(src / "item_vec.npy", _vectors(1000).astype(np.float16))
    np.save(src / "query_vec.npy", _vectors(20, seed=1).astype(np.float16))
    out = tmp_path / "ann.json"
    run_ann(src, out, 50, CFG, sha="s1")
    first = out.stat().st_mtime_ns
    assert json.loads(out.read_text())["source"] == src.name and json.loads(out.read_text())["git_sha"] == "s1"
    run_ann(src, out, 50, CFG, sha="s2")
    assert out.stat().st_mtime_ns == first
    np.save(src / "item_vec.npy", _vectors(1000, seed=5).astype(np.float16))
    run_ann(src, out, 50, CFG, sha="s2")
    assert json.loads(out.read_text())["git_sha"] == "s2"
