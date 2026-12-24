"""单个（模型，目标，种子）的训练与测试编排，已完成的部分自动跳过"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import polars as pl
from omegaconf import DictConfig

from feedrec.eval.results import evaluate, is_done, run_dir, save_predictions, save_run
from feedrec.features.pipeline import FeaturePipeline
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


def run_one(
    cfg: DictConfig, pipe: FeaturePipeline, load_split: Callable[[str], pl.DataFrame],
    model: str, target: str, seed: int, stage: str,
) -> None:
    path = run_dir(cfg, model, target, seed)
    todo = [s for s in STAGE_SPLITS[stage] if not is_done(path, s)]
    if not todo:
        log.info(f"已完成，跳过：{path.name} {stage}")
        return
    path.mkdir(parents=True, exist_ok=True)

    def labeled(split: str) -> pl.DataFrame:
        return load_split(split).filter(pl.col(target).is_not_null())

    ranker = make_ranker(model, cfg, pipe)
    if stage == "valid":
        if hasattr(ranker, "checkpoint_dir"):
            ranker.checkpoint_dir = path
        ranker.fit(labeled("train"), labeled("valid"), target, seed)
        ranker.save(path)
    else:
        ranker.load(path)
    for split in todo:
        df = labeled(split)
        pred = df.select("user_id", y=pl.col(target)).with_columns(score=pl.Series(ranker.predict(df)))
        save_predictions(path, split, pred)
        metrics = evaluate(pred)
        save_run(cfg, path, {"model": model, "target": target, "seed": seed}, split, metrics)
        log.info(f"{path.name} {split}：GAUC={metrics['gauc']:.4f} AUC={metrics['auc']:.4f}")


def feature_loader(cfg: DictConfig) -> Callable[[str], pl.DataFrame]:
    """带缓存地读取特征；设置 local_cache 时先从 Drive 复制到本地磁盘"""
    import shutil
    from functools import lru_cache

    src = Path(cfg.work_dir) / "features"

    @lru_cache
    def load(split: str) -> pl.DataFrame:
        f = src / f"{split}.parquet"
        if cfg.local_cache:
            local = Path(cfg.local_cache) / f.name
            stat = f.stat()
            if not local.exists() or local.stat().st_size != stat.st_size or local.stat().st_mtime < stat.st_mtime:
                local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, local)
            f = local
        return pl.read_parquet(f)

    return load
