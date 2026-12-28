"""随机流量的训练段与验证段特征。

单独存放在特征目录的 debias/ 下，不进入 SPLIT_FILTERS：后者参与特征指纹，
改动会使 M1、M2 的全部运行失效。随机流量不参与滚动统计、词表和标准化。
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import DictConfig

from feedrec.config import digest
from feedrec.data.labels import add_labels
from feedrec.data.schema import TARGETS
from feedrec.data.split import assign_split
from feedrec.features.pipeline import INPUT_COLUMNS, FeaturePipeline
from feedrec.features.store import attach_play_time, feature_dir, load_manifest
from feedrec.quality.contracts import DataContractViolation
from feedrec.utils.io import read_parquet, write_json, write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

DEBIAS_SPLITS = {"train_random": ("train", 1), "valid_random": ("valid", 1)}
_N_CHECK, _TOLERANCE = 1000, 1e-6


def debias_dir(cfg: DictConfig) -> Path:
    return feature_dir(cfg) / "debias"


def finetune_days(cfg: DictConfig) -> tuple[date, date]:
    """随机流量中可用于训练的日期，闭区间"""
    lo, hi = cfg.debias.days
    return date.fromisoformat(lo), date.fromisoformat(hi)


def _check_up_to_date(cfg: DictConfig, pipe: FeaturePipeline) -> None:
    """主特征、管线、日志三者必须一致，否则随机样本与主特征口径不同"""
    train = read_parquet(feature_dir(cfg) / "train.parquet")
    # 日志更新后没有重算特征时，主特征与管线彼此一致但都是旧的，只有与日志比对才能发现
    attach_play_time(cfg, "train", train)
    sample = train.sample(min(_N_CHECK, train.height), seed=0)
    again = pipe.transform(sample.select(INPUT_COLUMNS))
    close = np.allclose(again.select(pipe.dense).to_numpy(), sample.select(pipe.dense).to_numpy(), rtol=0, atol=_TOLERANCE)
    if not close or not again.select(pipe.sparse).equals(sample.select(pipe.sparse)):
        raise DataContractViolation("主训练特征与已保存的管线对不上：需重新运行 03_features.py")


def build_debias_features(cfg: DictConfig) -> None:
    main = load_manifest(cfg)["build_id"]
    pipe = FeaturePipeline.load(feature_dir(cfg) / "pipeline")
    _check_up_to_date(cfg, pipe)

    out = debias_dir(cfg)
    (out / "manifest.json").unlink(missing_ok=True)  # 重建期间视为不完整
    df = assign_split(read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet"), cfg)
    df = add_labels(df.filter(pl.col("is_rand") == 1), list(cfg.single_column_tabs))
    md5 = hashlib.md5()
    for name, (split, _) in DEBIAS_SPLITS.items():
        rows = df.filter(pl.col("split") == split)
        if split == "train":
            rows = rows.filter(pl.col("date").is_between(*finetune_days(cfg)))
        path = out / f"{name}.parquet"
        feats = pipe.transform(rows.select(*INPUT_COLUMNS, "time_ms", *TARGETS))
        # 指纹取自文件字节，而字节随 polars 版本变化：内容相同就不重写，避免无谓的全部重训
        if not (path.exists() and read_parquet(path).equals(feats)):
            write_parquet(feats, path)
        md5.update(path.read_bytes())
        log.info(f"{name}：{rows.height:,} 条")
    write_json({"main": main, "days": list(cfg.debias.days), "build_id": md5.hexdigest()[:12]}, out / "manifest.json")


def debias_build_id(cfg: DictConfig) -> str:
    f = debias_dir(cfg) / "manifest.json"
    manifest = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if (manifest.get("main"), manifest.get("days")) != (load_manifest(cfg)["build_id"], list(cfg.debias.days)):
        raise DataContractViolation(f"没有与当前主特征和 debias.days 对应的随机流量特征（{f.parent}）：请先运行 07_debias_data.py")
    return manifest["build_id"]


def load_debias(cfg: DictConfig, split: str) -> pl.DataFrame:
    debias_build_id(cfg)
    return read_parquet(debias_dir(cfg) / f"{split}.parquet")


# ---- 密度比权重 ----


def density_key(cfg: DictConfig) -> str:
    """决定权重取值与行序的全部输入；截断阈值在训练时才用到，不在其中"""
    return digest({"main": load_manifest(cfg)["build_id"], "debias": debias_build_id(cfg), "lgb": cfg.lgb, "tab": cfg.debias.tab, "n_folds": cfg.debias.n_folds})


def density_info(cfg: DictConfig) -> dict:
    f = debias_dir(cfg) / "density.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def weights_ready(cfg: DictConfig) -> bool:
    return (debias_dir(cfg) / "weights.parquet").exists() and density_info(cfg).get("key") == density_key(cfg)


def _weights_path(cfg: DictConfig) -> Path:
    if not weights_ready(cfg):
        raise DataContractViolation("没有与当前配置对应的密度比权重：请先运行 07_debias_data.py")
    return debias_dir(cfg) / "weights.parquet"


def load_weights(cfg: DictConfig) -> pl.Series:
    """与 train.parquet 逐行对应、未截断的权重；debias.tab 以外为空"""
    return read_parquet(_weights_path(cfg))["weight"]


def weights_id(cfg: DictConfig) -> str:
    return hashlib.md5(_weights_path(cfg).read_bytes()).hexdigest()[:12]


def clip_weights(w: np.ndarray, cap: float | None) -> np.ndarray:
    """先截断再归一，均值为 1"""
    w = w if cap is None else np.minimum(w, cap)
    return w / w.mean()


def training_weights(raw: pl.Series, cap: float | None) -> np.ndarray:
    """空值（其他 tab）的权重为 1。归一只在有权重的样本内做，否则截断会改变两类样本的相对权重"""
    out = np.ones(raw.len())
    has = raw.is_not_null().to_numpy()
    out[has] = clip_weights(raw.drop_nulls().to_numpy(), cap)
    return out


def effective_ratio(w: np.ndarray) -> float:
    """有效样本量占样本数的比例，权重全相等时为 1"""
    return float(w.sum() ** 2 / (w.size * (w**2).sum()))
