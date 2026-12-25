"""配置加载：base.yaml ← {profile}.yaml ← 命令行覆盖"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(profile: str, overrides: Sequence[str] = ()) -> DictConfig:
    base = OmegaConf.load(CONFIG_DIR / "base.yaml")
    prof = OmegaConf.load(CONFIG_DIR / f"{profile}.yaml")
    cfg = OmegaConf.merge(base, {"profile": profile}, prof)
    OmegaConf.set_struct(cfg, True)  # 拼错的覆盖项直接报错
    cfg.merge_with(OmegaConf.from_dotlist(list(overrides)))
    return cfg


def digest(obj: object) -> str:
    """配置片段的 12 位指纹"""
    data = OmegaConf.to_container(obj) if OmegaConf.is_config(obj) else obj
    text = json.dumps(data, sort_keys=True, default=OmegaConf.to_container)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def parse_cli(argv: list[str]) -> tuple[DictConfig, dict[str, str]]:
    """解析 key=value 参数；profile / model / stage 是脚本参数，其余覆盖配置"""
    args = dict(a.split("=", 1) for a in argv)
    script = {k: args.pop(k) for k in ("model", "stage") if k in args}
    profile = args.pop("profile", "pure")
    return load_config(profile, [f"{k}={v}" for k, v in args.items()]), script
