"""特征目录与清单：保证训练用的特征确实来自当前配置，且构建已完成"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl
from omegaconf import DictConfig

from feedrec.config import digest
from feedrec.data.split import assign_split
from feedrec.quality.contracts import DataContractViolation
from feedrec.utils.io import write_json

# 输出名 → (切分, 是否随机流量)
SPLIT_FILTERS = {
    "train": ("train", 0), "valid": ("valid", 0), "test_biased": ("test", 0), "test_random": ("test", 1)}


def feature_dir(cfg: DictConfig) -> Path:
    """目录名由影响特征的配置决定，消融实验不会覆盖主实验"""
    key = digest({"split": cfg.split, "tabs": cfg.single_column_tabs, "features": cfg.features})
    return Path(cfg.work_dir) / "features" / key


def fingerprint(path: Path) -> str:
    """特征内容的指纹：相同代码和数据重建后不变，内容有变则已有模型自动失效"""
    h = hashlib.md5()
    for name in SPLIT_FILTERS:
        h.update((path / f"{name}.parquet").read_bytes())
    return h.hexdigest()[:12]


def write_manifest(cfg: DictConfig, build_id: str) -> None:
    """必须最后写入；清单存在即表示构建完整"""
    write_json({"build_id": build_id}, feature_dir(cfg) / "manifest.json")


def load_manifest(cfg: DictConfig) -> dict[str, str]:
    f = feature_dir(cfg) / "manifest.json"
    if not f.exists():
        raise DataContractViolation(
            f"当前配置没有对应的完整特征（{f.parent}）：请用相同的配置参数先运行 03_features.py")
    return json.loads(f.read_text(encoding="utf-8"))


def attach_play_time(cfg: DictConfig, split: str, df: pl.DataFrame) -> pl.DataFrame:
    """给特征表补上当次播放时长（只能作标签）。df 必须是未经过滤的整个切分。

    不写进特征文件：那会改变特征指纹，使 M1 的全部运行失效。
    """
    # 真实日志中有前三列都相同的行，加上其余共有列才能发现它们的顺序变化
    keys = ["user_id", "video_id", "time_ms", "tab", "duration_ms", "is_click", "long_view", "is_like"]
    name, rand = SPLIT_FILTERS[split]
    log = pl.read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet",
                          columns=[*keys, "date", "is_rand", "play_time_ms"])
    rows = assign_split(log, cfg).filter((pl.col("split") == name) & (pl.col("is_rand") == rand))
    if not rows.select(keys).equals(df.select(keys)):
        raise DataContractViolation(f"{split} 的特征与 interim/log.parquet 行序不一致，说明生成特征后又重跑过 01_prepare.py："
            "需重新运行 03_features.py。若特征指纹因此改变，已有运行会全部重训")
    return df.with_columns(rows["play_time_ms"])
