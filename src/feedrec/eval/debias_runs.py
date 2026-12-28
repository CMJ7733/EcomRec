"""纠偏实验的分组、运行目录与选参。不导入 torch，训练和报告共用"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
from omegaconf import DictConfig

from feedrec.config import digest
from feedrec.eval.results import is_done, load_result
from feedrec.features.debias import debias_build_id, weights_id
from feedrec.features.store import load_manifest

VALID_SPLIT = "valid_random"
PRIMARY = "long_view"  # 主指标，也是选参依据
TESTED_GROUPS = ("none", "weight", "ft_rand", "ft_std")


class Variant(NamedTuple):
    group: str
    param: str
    value: float | None = None  # weight 为截断阈值，微调为学习率


PRE = Variant("pre", "-")


def variants(cfg: DictConfig) -> list[Variant]:
    """按训练顺序：微调依赖 pre"""
    caps = [Variant("weight", "capnone" if c is None else f"cap{c:g}", c) for c in cfg.debias.weight_caps]
    ft = [Variant(g, f"lr{lr:g}", lr) for g in ("ft_rand", "ft_std") for lr in cfg.debias.finetune.lrs]
    return [Variant("none", "-"), *caps, PRE, *ft]


def debias_run_dir(cfg: DictConfig, variant: Variant, seed: int) -> Path:
    """哈希只含影响该组的内容，调一组的参数不会作废其他组"""
    own: dict[str, object] = {"value": variant.value}
    if variant.group == "weight":
        own["weights"] = weights_id(cfg)
    if variant.group in ("pre", "ft_rand", "ft_std"):
        own["days"] = cfg.debias.days
    if variant.group in ("ft_rand", "ft_std"):
        own |= {"tab": cfg.debias.tab, "epochs": cfg.debias.finetune.epochs}
    key = digest({"features": load_manifest(cfg)["build_id"], "debias": debias_build_id(cfg),
                  "net": cfg.net, "single": cfg.single, "targets": cfg.debias.targets, "own": own})
    return Path(cfg.work_dir) / "runs" / f"debias_{variant.group}-{variant.param}-s{seed}-{key}"


def replay_file(cfg: DictConfig, run: Path) -> Path:
    """文件名含小时：改了回放设置不会误用旧名次"""
    return run / f"replay_h{cfg.debias.replay.hour}.parquet"


def valid_score(cfg: DictConfig, variant: Variant) -> float:
    """随机验证段的长播 GAUC，按种子平均"""
    dirs = [debias_run_dir(cfg, variant, s) for s in cfg.debias.seeds]
    if missing := [d.name for d in dirs if not is_done(d, VALID_SPLIT)]:
        raise FileNotFoundError(f"{VALID_SPLIT} 缺少这些运行：{missing}")
    scores = [load_result(d)["metrics"][VALID_SPLIT][f"{PRIMARY}/gauc"] for d in dirs]
    if None in scores:
        raise ValueError(f"{variant.group}-{variant.param} 在 {VALID_SPLIT} 上没有长播 GAUC，无法选参")
    return float(np.mean(scores))


def training_commits(cfg: DictConfig, selected: dict[str, Variant]) -> dict[str, str]:
    """选中各组与微调底座的训练提交；同组各种子不一致时报错"""
    commits = {}
    for v in (PRE, *selected.values()):
        shas = {load_result(debias_run_dir(cfg, v, s))["metrics"][VALID_SPLIT]["git_sha"] for s in cfg.debias.seeds}
        if len(shas) > 1:
            raise ValueError(f"{v.group} 各种子的训练来自不同提交：{sorted(shas)}，请删除旧运行后重训；重训 pre 时须一并删除 ft_rand 与 ft_std")
        commits[v.group] = shas.pop()
    return commits


def select_variants(cfg: DictConfig) -> dict[str, Variant]:
    """每组取长播验证分最高的参数。三个目标是独立的网络，按三项平均选会让次要目标左右主指标"""
    scores = {v: valid_score(cfg, v) for v in variants(cfg) if v.group in TESTED_GROUPS}
    return {g: max((v for v in scores if v.group == g), key=scores.get) for g in TESTED_GROUPS}
