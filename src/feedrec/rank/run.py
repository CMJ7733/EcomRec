"""单个（模型，目标，种子）的训练与测试编排，已完成的部分自动跳过"""
from __future__ import annotations

import shutil
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import polars as pl
from omegaconf import DictConfig

from feedrec.eval.results import (
    evaluate,
    git_sha,
    is_done,
    load_result,
    run_dir,
    save_predictions,
    save_run,
)
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir, load_manifest
from feedrec.utils.io import atomic_write
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

STAGE_SPLITS = {"valid": ["valid"], "test": ["test_biased", "test_random"]}


def make_ranker(model: str, cfg: DictConfig, pipe: FeaturePipeline):
    """按需导入，保证 LightGBM 与 torch 不出现在同一进程"""
    if model == "popularity":
        from feedrec.rank.popularity import PopularityRanker as Ranker
    elif model == "lgb":
        from feedrec.rank.lgb import LGBRanker as Ranker
    elif model == "deepfm":
        from feedrec.rank.trainer import DeepFMRanker as Ranker
    else:
        raise ValueError(f"未知模型：{model}")
    return Ranker(cfg, pipe)


def pending(path: Path, stage: str, filename: str, valid_split: str = "valid") -> list[str]:
    """该阶段还没完成的切分；为空时已写日志，调用方直接返回。valid_split 为训练阶段写出的切分"""
    splits = [valid_split] if stage == "valid" else STAGE_SPLITS[stage]
    todo = [s for s in splits if not is_done(path, s)]
    # 模型文件丢失（例如 Drive 未同步完）且还没测试过，需要重训
    tested = all(is_done(path, s) for s in STAGE_SPLITS["test"])
    if stage == "valid" and not tested and not (path / filename).exists():
        todo = splits
    if not todo:
        if stage == "valid" and (sha := load_result(path)["metrics"][valid_split]["git_sha"]) != git_sha():
            log.warning(f"{path.name} 由旧提交 {sha} 训练；若模型代码有改动，请删除该目录后重跑")
        log.info(f"已完成，跳过：{path.name} {stage}")
    return todo


def run_one(
    cfg: DictConfig, pipe: FeaturePipeline, load_split: Callable[[str], pl.DataFrame],
    model: str, target: str, seed: int, stage: str,
) -> None:
    path = run_dir(cfg, model, target, seed)
    ranker = make_ranker(model, cfg, pipe)
    todo = pending(path, stage, ranker.filename)
    if not todo:
        return
    path.mkdir(parents=True, exist_ok=True)

    def labeled(split: str) -> pl.DataFrame:
        return load_split(split).filter(pl.col(target).is_not_null())

    if stage == "valid":
        if hasattr(ranker, "checkpoint_dir"):
            ranker.checkpoint_dir = path
        ranker.fit(labeled("train"), labeled("valid"), target, seed)
        ranker.save(path)
    else:
        ranker.load(path)
    for split in todo:
        df = labeled(split)
        pred = df.select("user_id", "date", y=pl.col(target)).with_columns(score=pl.Series(ranker.predict(df)))
        save_predictions(path, split, pred)
        metrics = evaluate(pred)
        save_run(cfg, path, {"model": model, "target": target, "seed": seed}, split, metrics)
        log.info(f"{path.name} {split}：GAUC={metrics['gauc']:.4f} AUC={metrics['auc']:.4f}")


def feature_loader(cfg: DictConfig) -> Callable[[str], pl.DataFrame]:
    """带缓存地读取特征；设置 local_cache 时先从 Drive 复制到本地磁盘"""
    build_id = load_manifest(cfg)["build_id"]

    @lru_cache
    def load(split: str) -> pl.DataFrame:
        f = feature_dir(cfg) / f"{split}.parquet"
        if cfg.local_cache:
            local = Path(cfg.local_cache) / build_id / f.name
            if not local.exists():
                atomic_write(local, lambda p: shutil.copyfile(f, p))
            f = local
        return pl.read_parquet(f)

    return load
