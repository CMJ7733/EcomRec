"""M2 网络的训练与预测编排。一次运行 =（模型，种子），全部目标写入同一份联合预测文件"""
from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig

from feedrec.eval.rank_metrics import selection_score
from feedrec.eval.results import evaluate, net_run_dir, save_predictions, save_run
from feedrec.features.pipeline import FeaturePipeline
from feedrec.rank.losses import masked_bce
from feedrec.rank.multitask import build_net, count_params
from feedrec.rank.run import pending
from feedrec.rank.trainer import TensorData, predict, to_tensors, train_model
from feedrec.utils.io import atomic_write
from feedrec.utils.logger import get_logger
from feedrec.utils.seed import set_seed

log = get_logger(__name__)

NET_FILE = "net.pt"


class MultiTaskRunner:
    """单塔为每个目标各训练一个网络，其余模型用一个网络输出全部目标"""

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline, model: str) -> None:
        self._cfg, self._pipe, self._model = cfg, pipe, model
        self.targets = list(cfg.net.targets)
        self._groups = {t: [t] for t in self.targets} if model == "single" else {"multi": self.targets}
        self._nets: dict[str, nn.Module] = {}

    def _build(self, name: str) -> nn.Module:
        return build_net(self._cfg, self._model, self._pipe, len(self._groups[name]))

    def _tensors(self, df: pl.DataFrame) -> TensorData:
        return to_tensors(df, self._pipe.dense, self._pipe.sparse, self.targets)

    def _score_fn(self, targets: list[str]) -> Callable[[nn.Module, TensorData, int], float]:
        chosen = [t for t in targets if t in self._cfg.net.select_targets] or targets

        def score(model: nn.Module, valid: TensorData, batch_size: int) -> float:
            p, y = predict(model, valid, batch_size), valid.y.cpu().numpy()
            scores = []
            for i in map(targets.index, chosen):
                m = ~np.isnan(y[:, i])
                scores.append(selection_score(y[m, i], p[m, i], valid.user_id[m], valid.date[m]))
            return float(np.mean(scores))

        return score

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame, path: Path, seed: int) -> None:
        train_data, valid_data = self._tensors(train), self._tensors(valid)
        for name, targets in self._groups.items():
            log.info(f"训练 {self._model} / {name}")
            cols = [self.targets.index(t) for t in targets]
            set_seed(seed)
            net = self._build(name)
            train_model(net, train_data._replace(y=train_data.y[:, cols]),
                        valid_data._replace(y=valid_data.y[:, cols]),
                        self._cfg.net, path / f"ckpt_{name}", seed, masked_bce, self._score_fn(targets))
            self._nets[name] = net

    def save(self, path: Path) -> None:
        state = {name: net.state_dict() for name, net in self._nets.items()}
        atomic_write(path / NET_FILE, lambda p: torch.save(state, p))

    def load(self, path: Path) -> None:
        f = path / NET_FILE
        if not f.exists():
            raise FileNotFoundError(f"{f} 不存在，请先运行 stage=valid")
        for name, state in torch.load(f, map_location="cpu", weights_only=True).items():
            self._nets[name] = self._build(name)
            self._nets[name].load_state_dict(state)

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """联合预测，含全部样本：某目标无定义的行也有预测，融合时要用"""
        data = self._tensors(df)
        scores = {}
        for name, targets in self._groups.items():
            out = predict(self._nets[name].to(data.dense.device), data, self._cfg.net.batch_size * 4)
            scores |= {f"p_{t}": out[:, i] for i, t in enumerate(targets)}
        return df.select("user_id", "date", "tab", "duration_ms", *self.targets).with_columns(
            pl.Series(k, v) for k, v in scores.items())

    def metrics(self, pred: pl.DataFrame) -> dict[str, float]:
        out = {}
        for t in self.targets:
            rows = pred.filter(pl.col(t).is_not_null()).select("user_id", "date", y=t, score=f"p_{t}")
            out |= {f"{t}/{k}": v for k, v in evaluate(rows).items()}
        out["select"] = float(np.mean([out[f"{t}/gauc"] for t in self._cfg.net.select_targets]))
        counts = [count_params(net) for net in self._nets.values()]
        return out | {"n_nets": len(counts), "params_total": sum(c["total"] for c in counts),
                      "params_non_embedding": sum(c["non_embedding"] for c in counts)}


def run_net(
    cfg: DictConfig, pipe: FeaturePipeline, load_split: Callable[[str], pl.DataFrame],
    model: str, seed: int, stage: str,
) -> None:
    path = net_run_dir(cfg, model, seed)
    todo = pending(path, stage, NET_FILE)
    if not todo:
        return
    path.mkdir(parents=True, exist_ok=True)
    runner = MultiTaskRunner(cfg, pipe, model)
    if stage == "valid":
        runner.fit(load_split("train"), load_split("valid"), path, seed)
        runner.save(path)
    else:
        runner.load(path)
    for split in todo:
        pred = runner.predict(load_split(split))
        save_predictions(path, split, pred)
        metrics = runner.metrics(pred)
        save_run(cfg, path, {"model": model, "target": path.name.split("-")[1], "seed": seed}, split, metrics)
        shown = " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k.endswith("gauc") or k == "select")
        log.info(f"{path.name} {split}：{shown}")
    # 结果写完才删：在此之前断开，重跑时可直接从检查点恢复
    for ckpt in path.glob("ckpt_*"):
        shutil.rmtree(ckpt)
