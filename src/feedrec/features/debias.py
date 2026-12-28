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
    digest = hashlib.md5()
    for name, (split, _) in DEBIAS_SPLITS.items():
        rows = df.filter(pl.col("split") == split)
        if split == "train":
            rows = rows.filter(pl.col("date").is_between(*finetune_days(cfg)))
        path = out / f"{name}.parquet"
        write_parquet(pipe.transform(rows.select(*INPUT_COLUMNS, "time_ms", *TARGETS)), path)
        digest.update(path.read_bytes())
        log.info(f"{name}：{rows.height:,} 条")
    write_json({"main": main, "days": list(cfg.debias.days), "build_id": digest.hexdigest()[:12]}, out / "manifest.json")


def debias_build_id(cfg: DictConfig) -> str:
    f = debias_dir(cfg) / "manifest.json"
    manifest = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if (manifest.get("main"), manifest.get("days")) != (load_manifest(cfg)["build_id"], list(cfg.debias.days)):
        raise DataContractViolation(f"没有与当前主特征和 debias.days 对应的随机流量特征（{f.parent}）：请先运行 07_debias_data.py")
    return manifest["build_id"]


def load_debias(cfg: DictConfig, split: str) -> pl.DataFrame:
    debias_build_id(cfg)
    return read_parquet(debias_dir(cfg) / f"{split}.parquet")
