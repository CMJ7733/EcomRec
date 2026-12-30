"""视频文案向量：编码 → PCA → 分块存储，中断后从未完成的块继续。

只保存降维后的 float16 结果，原始维度的向量用完即弃。行序与召回的视频库相同，没有文案的视频为 0。
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import DictConfig, OmegaConf

from feedrec.features.store import feature_dir, load_manifest
from feedrec.quality.contracts import DataContractViolation
from feedrec.utils.io import atomic_write, read_parquet, write_json
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

Encoder = Callable[[list[str]], np.ndarray]
_HASH_DIM = 256


def text_dir(cfg: DictConfig) -> Path:
    return feature_dir(cfg) / "text"


def make_encoder(cfg: DictConfig) -> Encoder:
    t = cfg.text
    if t.model == "hash":
        from sklearn.feature_extraction.text import HashingVectorizer

        hasher = HashingVectorizer(analyzer="char", ngram_range=(1, 2), n_features=_HASH_DIM)
        return lambda texts: hasher.transform(texts).toarray().astype(np.float32)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(t.model, revision=t.revision)
    model.max_seq_length = t.max_length
    return lambda texts: model.encode(texts, batch_size=t.batch_size, normalize_embeddings=True, show_progress_bar=False)


def _save(path: Path, writer: Callable, *args, **kwargs) -> None:
    def write(tmp: Path) -> None:
        with open(tmp, "wb") as f:  # 传文件对象，否则 numpy 会给临时文件名补后缀
            writer(f, *args, **kwargs)

    atomic_write(path, write)


def _settings(cfg: DictConfig) -> dict:
    return {"main": load_manifest(cfg)["build_id"], "text": OmegaConf.to_container(cfg.text)}


def _fit_pca(cfg: DictConfig, texts: np.ndarray, fit_items: np.ndarray, encoder: Encoder) -> dict[str, np.ndarray]:
    from sklearn.decomposition import PCA

    items = np.sort(fit_items[texts[fit_items] != ""])
    if items.size > cfg.text.pca_sample:
        items = np.sort(np.random.default_rng(0).choice(items, cfg.text.pca_sample, replace=False))
    log.info(f"用 {items.size:,} 个训练期视频拟合 PCA")
    pca = PCA(cfg.text.dim, svd_solver="covariance_eigh").fit(encoder(texts[items].tolist()))
    log.info(f"前 {cfg.text.dim} 维保留方差 {pca.explained_variance_ratio_.sum():.3f}")
    return {"mean": pca.mean_, "components": pca.components_}


def build_text_vectors(cfg: DictConfig, library: pl.DataFrame, fit_items: np.ndarray, encoder: Encoder) -> None:
    """library 含 item（行号）与 video_id；fit_items 为训练期及以前有普通曝光的物品，PCA 只用它们"""
    out, captions = text_dir(cfg), Path(cfg.work_dir) / "interim" / "captions.parquet"
    inputs = hashlib.md5(captions.read_bytes() + library["video_id"].to_numpy().tobytes()
                         + np.sort(fit_items).tobytes()).hexdigest()
    settings = _settings(cfg) | {"inputs": inputs}
    params = out / "params.json"
    if not (params.exists() and json.loads(params.read_text(encoding="utf-8")) == settings):
        (out / "manifest.json").unlink(missing_ok=True)
        params.unlink(missing_ok=True)
        for old in [*out.glob("part-*.npy"), *out.glob("pca.npz")]:  # 由其他设置生成，不能混用
            old.unlink()
        write_json(settings, params)
    if (out / "manifest.json").exists():
        log.info("文案向量已完成，跳过")
        return

    texts = library.select("video_id").join(read_parquet(captions), on="video_id", how="left", maintain_order="left")[
        "text"].fill_null("").to_numpy()
    if not (out / "pca.npz").exists():
        _save(out / "pca.npz", np.savez, **_fit_pca(cfg, texts, fit_items, encoder))
    pca = np.load(out / "pca.npz")

    starts = range(0, texts.size, cfg.text.chunk)
    todo = [i for i in range(len(starts)) if not (out / f"part-{i:05d}.npy").exists()]
    for n, i in enumerate(todo):
        begin, chunk = time.time(), texts[starts[i]:starts[i] + cfg.text.chunk]
        vectors, has = np.zeros((chunk.size, cfg.text.dim), dtype=np.float16), chunk != ""
        if has.any():
            vectors[has] = (encoder(chunk[has].tolist()) - pca["mean"]) @ pca["components"].T
        _save(out / f"part-{i:05d}.npy", np.save, vectors)
        if n == 0:
            log.info(f"第一块用时 {time.time() - begin:.0f} 秒，其余 {len(todo) - 1} 块预计还需 "
                     f"{(time.time() - begin) * (len(todo) - 1) / 60:.0f} 分钟")

    md5 = hashlib.md5()
    for i in range(len(starts)):
        md5.update((out / f"part-{i:05d}.npy").read_bytes())
    write_json(settings | {"n": int(texts.size), "parts": len(starts), "build_id": md5.hexdigest()[:12]}, out / "manifest.json")


def _manifest(cfg: DictConfig) -> dict:
    f = text_dir(cfg) / "manifest.json"
    manifest = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if any(manifest.get(k) != v for k, v in _settings(cfg).items()):
        raise DataContractViolation(f"没有与当前配置对应的文案向量（{f.parent}）：请先运行 12_text_vectors.py")
    return manifest


def text_id(cfg: DictConfig) -> str:
    return _manifest(cfg)["build_id"]


def load_text(cfg: DictConfig) -> np.ndarray:
    """（视频数 × dim），float16，第 i 行对应视频库第 i 个视频"""
    return np.concatenate([np.load(text_dir(cfg) / f"part-{i:05d}.npy") for i in range(_manifest(cfg)["parts"])])
