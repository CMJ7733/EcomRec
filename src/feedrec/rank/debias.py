"""随机流量纠偏的训练与测试。各组都用随机验证段早停，只差训练数据。本模块不得导入 lightgbm"""
from __future__ import annotations

import shutil
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from feedrec.eval.debias_runs import (
    PRE,
    VALID_SPLIT,
    Variant,
    debias_run_dir,
    select_variants,
    training_commits,
    variants,
)
from feedrec.eval.results import save_predictions, save_run
from feedrec.features.debias import finetune_days, load_debias, load_weights, training_weights
from feedrec.features.pipeline import FeaturePipeline
from feedrec.rank.losses import masked_bce, weighted_bce
from feedrec.rank.net_run import NET_FILE, MultiTaskRunner
from feedrec.rank.run import feature_loader, pending
from feedrec.rank.trainer import train_model
from feedrec.utils.io import write_json
from feedrec.utils.logger import get_logger
from feedrec.utils.seed import set_seed

log = get_logger(__name__)


class DebiasData:
    """各组共用的数据，只读取一次"""

    def __init__(self, cfg: DictConfig) -> None:
        self._cfg, self._load = cfg, feature_loader(cfg)

    @cached_property
    def train(self) -> pl.DataFrame:
        return self._load("train")

    @cached_property
    def train_random(self) -> pl.DataFrame:
        return load_debias(self._cfg, "train_random")

    @cached_property
    def valid_random(self) -> pl.DataFrame:
        return load_debias(self._cfg, VALID_SPLIT)

    @cached_property
    def _raw_weights(self) -> pl.Series:
        return load_weights(self._cfg)

    def rows(self, variant: Variant, seed: int) -> tuple[pl.DataFrame, np.ndarray | None]:
        """训练样本与样本权重"""
        if variant.group == "none":
            return self.train, None
        if variant.group == "weight":
            return self.train, training_weights(self._raw_weights, variant.value)
        if variant.group == "pre":
            return self.train.filter(pl.col("date") < finetune_days(self._cfg)[0]), None
        return self._finetune_rows(variant.group, seed), None

    def _finetune_rows(self, group: str, seed: int) -> pl.DataFrame:
        """两组等量，且只含同一个 tab；抽样只由种子决定"""
        keep = (pl.col("tab") == self._cfg.debias.tab) & pl.col("date").is_between(*finetune_days(self._cfg))
        rows = {"ft_rand": self.train_random.filter(keep), "ft_std": self.train.filter(keep)}
        return rows[group].sample(min(df.height for df in rows.values()), seed=seed)


class DebiasRunner(MultiTaskRunner):
    """与 M2 单塔相同的网络，每个目标一个"""

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline) -> None:
        super().__init__(OmegaConf.merge(cfg, {"net": {"targets": cfg.debias.targets, "select_targets": cfg.debias.targets}}), pipe, "single")

    def net(self, target: str) -> nn.Module:
        return self._nets[target]

    def fit_variant(
        self, variant: Variant, data: DebiasData, path: Path, seed: int, base: DebiasRunner | None,
    ) -> dict[str, dict[str, list[float]]]:
        """base 非空时从它的权重开始微调。返回每个目标的训练历史"""
        rows, weights = data.rows(variant, seed)
        for t in self.targets:
            if not (rows[t] == 1).any():
                raise ValueError(f"{variant.group}（种子 {seed}）的训练样本中 {t} 没有正样本")
        net_cfg = self._cfg.net
        if base is not None:
            net_cfg = OmegaConf.merge(net_cfg, {"lr": variant.value, "epochs": self._cfg.debias.finetune.epochs})
        train, valid = self._tensors(rows, self.targets), self._tensors(data.valid_random, self.targets)
        extra = None if weights is None else torch.tensor(weights[:, None], dtype=torch.float32, device=train.y.device)

        history = {}
        for i, t in enumerate(self.targets):
            log.info(f"训练 {variant.group}-{variant.param} s{seed} / {t}：{rows.height:,} 条")
            set_seed(seed)
            net = self._build(t)
            if base is not None:
                net.load_state_dict(base.net(t).state_dict())
            y = train.y[:, [i]]
            history[t] = train_model(
                net, train._replace(y=y if extra is None else torch.cat([y, extra], 1)),
                valid._replace(y=valid.y[:, [i]]), net_cfg, path / f"ckpt_{t}", seed,
                masked_bce if extra is None else weighted_bce, self._score_fn([t]))
            self._nets[t] = net
        return history


def predict_split(
    cfg: DictConfig, runner: DebiasRunner, path: Path, variant: Variant, seed: int, split: str, df: pl.DataFrame,
) -> None:
    pred = runner.predict(df)
    save_predictions(path, split, pred)
    metrics = runner.metrics(pred)
    save_run(cfg, path, {"model": f"debias_{variant.group}", "target": variant.param, "seed": seed}, split, metrics)
    log.info(f"{path.name} {split}：" + " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k.endswith("gauc")))


def train_debias(cfg: DictConfig, pipe: FeaturePipeline) -> None:
    """训练全部组与参数，只写随机验证段的预测与指标"""
    data = DebiasData(cfg)
    for seed in cfg.debias.seeds:
        for variant in variants(cfg):
            path = debias_run_dir(cfg, variant, seed)
            if not pending(path, "valid", NET_FILE, VALID_SPLIT):
                continue
            path.mkdir(parents=True, exist_ok=True)
            base = None
            if variant.group in ("ft_rand", "ft_std"):
                base = DebiasRunner(cfg, pipe)
                base.load(debias_run_dir(cfg, PRE, seed))
            runner = DebiasRunner(cfg, pipe)
            write_json(runner.fit_variant(variant, data, path, seed, base), path / "history.json")
            runner.save(path)
            predict_split(cfg, runner, path, variant, seed, VALID_SPLIT, data.valid_random)
            for ckpt in path.glob("ckpt_*"):  # 结果写完才删，在此之前断开可从检查点恢复
                shutil.rmtree(ckpt)


def test_debias(cfg: DictConfig, pipe: FeaturePipeline) -> None:
    """只对每组选中的参数预测两个测试切分"""
    load = feature_loader(cfg)
    selected = select_variants(cfg)
    training_commits(cfg, selected)  # 测试集只跑一次，报告会拒绝的运行要在预测之前拦下
    log.info("选中：" + "，".join(f"{g} {v.param}" for g, v in selected.items()))
    for variant in selected.values():
        for seed in cfg.debias.seeds:
            path = debias_run_dir(cfg, variant, seed)
            if not (todo := pending(path, "test", NET_FILE)):
                continue
            runner = DebiasRunner(cfg, pipe)
            runner.load(path)
            for split in todo:
                predict_split(cfg, runner, path, variant, seed, split, load(split))
