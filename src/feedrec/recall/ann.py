"""Faiss HNSW 与精确检索的对比：重合度、内存、耗时。

本模块不得导入 torch、lightgbm、sklearn：它们各自带一份 OpenMP，macOS 上同进程会死锁。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np
from omegaconf import DictConfig

from feedrec.utils.io import write_json
from feedrec.utils.logger import get_logger

log = get_logger(__name__)


def build_flat(items: np.ndarray) -> faiss.Index:
    index = faiss.IndexFlatIP(items.shape[1])
    index.add(items)
    return index


def build_hnsw(items: np.ndarray, cfg: DictConfig) -> faiss.Index:
    index = faiss.IndexHNSWFlat(items.shape[1], cfg.m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = cfg.ef_construction
    index.add(items)
    return index


def search(index: faiss.Index, queries: np.ndarray, k: int, ef_search: int | None = None) -> np.ndarray:
    if ef_search is not None:
        index.hnsw.efSearch = ef_search
    return index.search(queries, k)[1]


def overlap(exact: np.ndarray, approx: np.ndarray) -> float:
    """两者前 K 个的重合比例。HNSW 找不满时用 -1 补位，不算命中，分母仍为 K"""
    hits = [np.intersect1d(a[a >= 0], b[b >= 0]).size for a, b in zip(exact, approx)]
    return float(np.mean(hits) / exact.shape[1])


def _latency(index: faiss.Index, queries: np.ndarray, k: int, n: int) -> dict[str, float]:
    """单线程逐条查询"""
    threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    times = []
    for i in range(n):
        q = queries[i % len(queries)][None]
        start = time.perf_counter()
        index.search(q, k)
        times.append((time.perf_counter() - start) * 1000)
    faiss.omp_set_num_threads(threads)
    return {"p50_ms": float(np.percentile(times, 50)), "p99_ms": float(np.percentile(times, 99))}


def _size_mb(index: faiss.Index) -> float:
    with tempfile.TemporaryDirectory() as d:
        faiss.write_index(index, f"{d}/index")
        return os.path.getsize(f"{d}/index") / 2**20


def _cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _normalized(x: np.ndarray) -> np.ndarray:
    """向量以 float16 保存，转回 float32 后重新归一化，内积才等于余弦"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    faiss.normalize_L2(x)
    return x


def bench_ann(items: np.ndarray, queries: np.ndarray, k: int, cfg: DictConfig) -> dict:
    if min(cfg.ef_search) < k:
        raise ValueError(f"ef_search 不能小于 K={k}，否则候选数不够填满结果：{list(cfg.ef_search)}")
    items, queries = _normalized(items), _normalized(queries)
    rows, exact = [], None
    for name, build in (("Flat", build_flat), ("HNSW", lambda x: build_hnsw(x, cfg))):
        start = time.perf_counter()
        index = build(items)
        shared = {"build_s": time.perf_counter() - start, "size_mb": _size_mb(index)}
        for ef in [None] if name == "Flat" else list(cfg.ef_search):
            got = search(index, queries, k, ef)
            exact = got if exact is None else exact
            row = {"index": name if ef is None else f"{name} ef={ef}", **shared, "overlap": overlap(exact, got),
                   **_latency(index, queries, k, cfg.n_latency)}
            log.info(" ".join(f"{key}={v:.4g}" if isinstance(v, float) else str(v) for key, v in row.items()))
            rows.append(row)
        del index
    return {"rows": rows, "k": k, "n_items": len(items), "n_queries": len(queries), "dim": items.shape[1],
            "m": cfg.m, "ef_construction": cfg.ef_construction, "n_latency": cfg.n_latency,
            "build_threads": faiss.omp_get_max_threads(), "cpu": _cpu_name(), "cores": os.cpu_count(), "faiss": faiss.__version__}


def run_ann(source: Path, out: Path, k: int, cfg: DictConfig, sha: str) -> None:
    """source 为双塔的运行目录。向量与参数都没变时跳过"""
    files = [source / "item_vec.npy", source / "query_vec.npy"]
    if missing := [f.name for f in files if not f.exists()]:
        raise FileNotFoundError(f"{source} 缺少 {missing}：请先运行 13_recall.py model=tt stage=test")
    key = hashlib.md5(b"".join(f.read_bytes() for f in files) + json.dumps([k, dict(cfg)], default=list).encode()).hexdigest()
    if out.exists() and json.loads(out.read_text(encoding="utf-8"))["key"] == key:
        log.info("索引对比已完成，跳过")
        return
    result = bench_ann(*(np.load(f) for f in files), k, cfg)
    write_json(result | {"source": source.name, "key": key, "git_sha": sha}, out)
