"""M4 各组的定义与运行目录。不导入 torch，训练和报告共用"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from omegaconf import DictConfig

from feedrec.config import digest
from feedrec.features.sequence import seq_build_id
from feedrec.features.store import load_manifest
from feedrec.features.text import text_id


class SeqVariant(NamedTuple):
    name: str
    span: int       # 在最近多少条历史中检索，0 为空历史
    realtime: bool  # 历史是否包含当天


def seq_variants(cfg: DictConfig) -> list[SeqVariant]:
    spans = sorted(cfg.seq.spans)
    return [*(SeqVariant(f"seq{n}", n, False) for n in (0, *spans)), SeqVariant(f"seq{spans[0]}_rt", spans[0], True)]


def seq_run_dir(cfg: DictConfig, variant: SeqVariant, seed: int) -> Path:
    """哈希只含影响该组的内容：增减 spans 不会作废其他长度"""
    shared = {k: v for k, v in cfg.seq.items() if k != "spans"}
    key = digest({"features": load_manifest(cfg)["build_id"], "seq": seq_build_id(cfg), "net": cfg.net,
                  "single": cfg.single, "shared": shared, "span": variant.span, "realtime": variant.realtime})
    return Path(cfg.work_dir) / "runs" / f"{variant.name}-{cfg.seq.target}-s{seed}-{key}"


RECALL_BASELINES = ("pop", "itemcf")
TWO_TOWERS = ("tt", "tt_text", "tt_hard")
RECALL_MODELS = (*RECALL_BASELINES, *TWO_TOWERS)


def recall_seeds(cfg: DictConfig, model: str) -> list[int]:
    """热门与 ItemCF 没有随机性，只跑一次"""
    return [0] if model in RECALL_BASELINES else list(cfg.seeds)


def _recall_params(cfg: DictConfig, model: str) -> object:
    r = cfg.recall
    if model == "pop":
        return r.popular_days
    if model == "itemcf":
        return r.itemcf_decays
    if model not in TWO_TOWERS:
        raise ValueError(f"未知召回模型：{model}")
    params: dict[str, object] = {k: v for k, v in r.two_tower.items() if k != "hard_weight"}
    if model == "tt_hard":
        params["hard_weight"] = r.two_tower.hard_weight
    if model == "tt_text":
        params["text"] = text_id(cfg)
    return params


def recall_run_dir(cfg: DictConfig, model: str, seed: int) -> Path:
    key = digest({"features": load_manifest(cfg)["build_id"], "k": max(cfg.recall.ks), "params": _recall_params(cfg, model)})
    return Path(cfg.work_dir) / "runs" / f"rc_{model}-recall-s{seed}-{key}"
