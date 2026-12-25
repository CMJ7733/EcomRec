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

from feedrec.eval.rank_metrics import gauc, selection_score, user_day_auc
from feedrec.eval.results import (
    WATCH_MODELS,
    evaluate,
    net_run_dir,
    save_predictions,
    save_run,
)
from feedrec.eval.watch_metrics import user_day_xauc
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import attach_play_time
from feedrec.rank.losses import log_mse, masked_bce, quantile_mse, wlr_loss
from feedrec.rank.multitask import build_net, count_params
from feedrec.rank.run import pending
from feedrec.rank.trainer import TensorData, predict, to_tensors, train_model
from feedrec.rank.watch import D2QTransform
from feedrec.utils.io import atomic_write
from feedrec.utils.logger import get_logger
from feedrec.utils.seed import set_seed

log = get_logger(__name__)

NET_FILE = "net.pt"


class _Runner:
    """一次运行中的全部网络：名称 → 输出列"""

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline, model: str, groups: dict[str, list[str]]) -> None:
        self._cfg, self._pipe, self._model, self._groups = cfg, pipe, model, groups
        self._nets: dict[str, nn.Module] = {}

    def _build(self, name: str) -> nn.Module:
        return build_net(self._cfg, self._model, self._pipe, len(self._groups[name]))

    def _tensors(self, df: pl.DataFrame, target: str | list[str]) -> TensorData:
        return to_tensors(df, self._pipe.dense, self._pipe.sparse, target)

    def prepare(self, split: str, df: pl.DataFrame) -> pl.DataFrame:
        return df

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

    def _param_counts(self) -> dict[str, int]:
        counts = [count_params(net) for net in self._nets.values()]
        return {"n_nets": len(counts), "params_total": sum(c["total"] for c in counts),
                "params_non_embedding": sum(c["non_embedding"] for c in counts)}


class MultiTaskRunner(_Runner):
    """单塔为每个目标各训练一个网络，其余模型用一个网络输出全部目标"""

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline, model: str) -> None:
        self.targets = list(cfg.net.targets)
        super().__init__(cfg, pipe, model,
                         {t: [t] for t in self.targets} if model == "single" else {"multi": self.targets})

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
        train_data, valid_data = self._tensors(train, self.targets), self._tensors(valid, self.targets)
        for name, targets in self._groups.items():
            log.info(f"训练 {self._model} / {name}")
            cols = [self.targets.index(t) for t in targets]
            set_seed(seed)
            net = self._build(name)
            train_model(net, train_data._replace(y=train_data.y[:, cols]),
                        valid_data._replace(y=valid_data.y[:, cols]),
                        self._cfg.net, path / f"ckpt_{name}", seed, masked_bce, self._score_fn(targets))
            self._nets[name] = net

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """联合预测，含全部样本：某目标无定义的行也有预测，融合时要用"""
        data = self._tensors(df, self.targets)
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
        return out | self._param_counts()


class WatchRunner(_Runner):
    """时长模型。只用单列样本：双列未点击时播放为 0，反映的是没点开，而按点击筛选又会用到当次结果"""

    transform_file = "d2q.json"

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline, model: str) -> None:
        super().__init__(cfg, pipe, model, {"watch": ["watch"]})
        self._d2q: D2QTransform | None = None

    def prepare(self, split: str, df: pl.DataFrame) -> pl.DataFrame:
        return attach_play_time(self._cfg, split, df).filter(
            pl.col("tab").is_in(list(self._cfg.single_column_tabs)))

    def _train_tensors(self, train: pl.DataFrame) -> TensorData:
        cap = train["play_time_ms"].quantile(self._cfg.watch.clip_quantile)
        train = train.with_columns(pl.col("play_time_ms").clip(upper_bound=cap).cast(pl.Float64))
        if self._model == "wt_d2q":
            play, duration = train["play_time_ms"].to_numpy(), train["duration_ms"].to_numpy()
            self._d2q = D2QTransform(self._cfg.watch.n_buckets).fit(play, duration)
            return self._tensors(train.with_columns(_y=self._d2q.to_quantile(play, duration)), "_y")
        train = train.with_columns(_y=pl.col("play_time_ms") / 1000)
        return self._tensors(train, "_y" if self._model == "wt_log" else ["is_click", "_y"])

    def _scores(self, net: nn.Module, data: TensorData, duration_ms: np.ndarray, batch_size: int) -> dict[str, np.ndarray]:
        """指数在 float64 下计算，避免 float32 溢出；不截断，否则会产生同分、改变排序"""
        out = predict(net, data, batch_size, activation=lambda x: x)[:, 0]
        if self._model == "wt_log":
            return {"score": np.expm1(out)}
        if self._model == "wt_wlr":
            return {"score": np.exp(out)}
        q = 1 / (1 + np.exp(-out))
        return {"score": self._d2q.to_ms(q, duration_ms) / 1000, "quantile": q}

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame, path: Path, seed: int) -> None:
        duration, play = valid["duration_ms"].to_numpy(), valid["play_time_ms"].to_numpy()

        def score(model: nn.Module, data: TensorData, batch_size: int) -> float:
            s = self._scores(model, data, duration, batch_size)["score"]
            return gauc(user_day_xauc(play, s, data.user_id, data.date))

        log.info(f"训练 {self._model}")
        loss = {"wt_log": log_mse, "wt_wlr": wlr_loss, "wt_d2q": quantile_mse}[self._model]
        train_data = self._train_tensors(train)
        set_seed(seed)
        net = self._build("watch")
        train_model(net, train_data, self._tensors(valid, "play_time_ms"), self._cfg.net,
                    path / "ckpt_watch", seed, loss, score)
        self._nets["watch"] = net

    def save(self, path: Path) -> None:
        if self._d2q is not None:
            self._d2q.save(path / self.transform_file)
        super().save(path)

    def load(self, path: Path) -> None:
        super().load(path)
        if self._model == "wt_d2q":
            self._d2q = D2QTransform.load(path / self.transform_file)

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        data = self._tensors(df, "play_time_ms")
        net = self._nets["watch"].to(data.dense.device)
        scores = self._scores(net, data, df["duration_ms"].to_numpy(), self._cfg.net.batch_size * 4)
        return df.select("user_id", "date", "duration_ms", "long_view", play_ms="play_time_ms").with_columns(
            pl.Series(k, v) for k, v in scores.items())

    def metrics(self, pred: pl.DataFrame) -> dict[str, float]:
        play, s, u, d, y = (pred[c].to_numpy() for c in ("play_ms", "score", "user_id", "date", "long_view"))
        # WLR 的几率高估时长，不能当作秒数
        mae = float("nan") if self._model == "wt_wlr" else float(np.abs(np.maximum(s, 0) - play / 1000).mean())
        return {"xauc": gauc(user_day_xauc(play, s, u, d)), "mae": mae,
                "long_view_gauc": gauc(user_day_auc(y, s, u, d)), "n": pred.height, **self._param_counts()}


def run_net(
    cfg: DictConfig, pipe: FeaturePipeline, load_split: Callable[[str], pl.DataFrame],
    model: str, seed: int, stage: str,
) -> None:
    path = net_run_dir(cfg, model, seed)
    todo = pending(path, stage, NET_FILE)
    if not todo:
        return
    path.mkdir(parents=True, exist_ok=True)
    runner = (WatchRunner if model in WATCH_MODELS else MultiTaskRunner)(cfg, pipe, model)

    def data(split: str) -> pl.DataFrame:
        return runner.prepare(split, load_split(split))

    if stage == "valid":
        runner.fit(data("train"), data("valid"), path, seed)
        runner.save(path)
    else:
        runner.load(path)
    for split in todo:
        pred = runner.predict(data(split))
        save_predictions(path, split, pred)
        metrics = runner.metrics(pred)
        save_run(cfg, path, {"model": model, "target": path.name.split("-")[1], "seed": seed}, split, metrics)
        shown = " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k.endswith("gauc") or k in ("select", "xauc", "mae"))
        log.info(f"{path.name} {split}：{shown}")
    # 结果写完才删：在此之前断开，重跑时可直接从检查点恢复
    for ckpt in path.glob("ckpt_*"):
        shutil.rmtree(ckpt)
