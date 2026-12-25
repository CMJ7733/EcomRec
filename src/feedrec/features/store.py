"""特征目录与清单：保证训练用的特征确实来自当前配置，且构建已完成"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omegaconf import DictConfig

from feedrec.config import digest
from feedrec.quality.contracts import DataContractViolation
from feedrec.utils.io import write_json

FEATURE_SPLITS = ("train", "valid", "test_biased", "test_random")


def feature_dir(cfg: DictConfig) -> Path:
    """目录名由影响特征的配置决定，消融实验不会覆盖主实验"""
    key = digest({"split": cfg.split, "tabs": cfg.single_column_tabs, "features": cfg.features})
    return Path(cfg.work_dir) / "features" / key


def fingerprint(path: Path) -> str:
    """特征内容的指纹：相同代码和数据重建后不变，内容有变则已有模型自动失效"""
    h = hashlib.md5()
    for name in FEATURE_SPLITS:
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
