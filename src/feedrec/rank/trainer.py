"""可断点续训的训练循环。本模块不得导入 lightgbm"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig

from feedrec.eval.rank_metrics import selection_score
from feedrec.features.pipeline import FeaturePipeline
from feedrec.rank.deepfm import DeepFM
from feedrec.utils.device import pick_device
from feedrec.utils.io import atomic_write
from feedrec.utils.logger import get_logger
from feedrec.utils.seed import set_seed

log = get_logger(__name__)


class TensorData(NamedTuple):
    dense: torch.Tensor
    sparse: torch.Tensor
    y: torch.Tensor
    user_id: np.ndarray  # 原始用户编号，只用于 GAUC 分组
    date: np.ndarray


def to_tensors(df: pl.DataFrame, dense: list[str], sparse: list[str], target: str | list[str]) -> TensorData:
    """数据整体放到设备上，训练时按索引取批。target 为列表时 y 是二维，空值为 nan"""
    device = pick_device()
    y = df[target] if isinstance(target, str) else df.select(pl.col(target).cast(pl.Float32))
    return TensorData(
        torch.tensor(df.select(dense).to_numpy(), dtype=torch.float32, device=device),
        torch.tensor(df.select(sparse).to_numpy(), dtype=torch.long, device=device),
        torch.tensor(y.to_numpy(), dtype=torch.float32, device=device),
        df["user_id"].to_numpy(),
        df["date"].to_numpy(),
    )


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    # T4 只能模拟 bf16，比 fp16 慢
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def _restore_scaler(scaler: torch.amp.GradScaler, state: dict) -> None:
    """检查点可能来自使用 bf16 的卡，此时没有 scaler 状态，用初始值即可"""
    if state:
        scaler.load_state_dict(state)


def predict(
    model: nn.Module, data: TensorData, batch_size: int,
    activation: Callable[[torch.Tensor], torch.Tensor] = torch.sigmoid,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = [activation(model(d, s)) for d, s in
               zip(data.dense.split(batch_size), data.sparse.split(batch_size))]
    return torch.cat(out).cpu().numpy().astype(np.float64)


def _valid_score(model: nn.Module, valid: TensorData, batch_size: int) -> float:
    return selection_score(valid.y.cpu().numpy(), predict(model, valid, batch_size), valid.user_id, valid.date)


def _rng_state() -> dict:
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _load_checkpoint(path: Path, device: torch.device) -> dict | None:
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception as e:  # 损坏的检查点不应阻止训练
        log.warning(f"检查点无法读取，从头训练：{path}（{e}）")
        return None


def train_model(
    model: nn.Module, train: TensorData, valid: TensorData, cfg: DictConfig, ckpt_dir: Path, seed: int,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    score_fn: Callable[[nn.Module, TensorData, int], float] | None = None,
) -> dict[str, list[float]]:
    """训练并恢复验证集最优权重。ckpt_dir/last.pt 存在时自动续训。

    cfg 为 cfg.deepfm 或 cfg.net；loss_fn 与 score_fn 默认为二分类交叉熵和单目标 GAUC。
    """
    device = train.dense.device
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp = _amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    loss_fn, score_fn = loss_fn or nn.BCEWithLogitsLoss(), score_fn or _valid_score
    history: dict[str, list[float]] = {"train_loss": [], "valid_score": []}
    best_state, best, bad, start = None, -math.inf, 0, 0

    ckpt_path = Path(ckpt_dir) / "last.pt"
    if ckpt := _load_checkpoint(ckpt_path, device):
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        _restore_scaler(scaler, ckpt["scaler"])
        history, best_state = ckpt["history"], ckpt["best_state"]
        best, bad, start = ckpt["best"], ckpt["bad"], ckpt["epoch"]
        torch.set_rng_state(ckpt["rng"]["cpu"].cpu())
        if ckpt["rng"]["cuda"] and device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng"]["cuda"]])
        log.info(f"从第 {start} 轮之后继续训练")

    for epoch in range(start, cfg.epochs):
        if bad >= cfg.patience:
            break
        model.train()
        # 洗牌只由种子和轮次决定，不受其他随机操作影响
        order = torch.randperm(train.y.shape[0], generator=torch.Generator().manual_seed(seed + epoch))
        total = torch.zeros((), device=device)
        for idx in order.to(device).split(cfg.batch_size):
            if idx.numel() < 2:  # BatchNorm 至少需要两条样本
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                loss = loss_fn(model(train.dense[idx], train.sparse[idx]), train.y[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.detach() * idx.numel()

        score = score_fn(model, valid, cfg.batch_size * 4)
        history["train_loss"].append(total.item() / train.y.shape[0])
        history["valid_score"].append(score)
        log.info(f"第 {epoch + 1}/{cfg.epochs} 轮 loss={history['train_loss'][-1]:.4f} 验证={score:.4f}")
        if score > best:
            best, bad, best_state = score, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
        state = {
            "model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "best_state": best_state, "best": best, "bad": bad,
            "epoch": epoch + 1, "rng": _rng_state(),  # 在验证之后保存
        }
        atomic_write(ckpt_path, lambda p, s=state: torch.save(s, p))

    model.load_state_dict(best_state)
    return history


class DeepFMRanker:
    filename = "deepfm.pt"

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline) -> None:
        self._cfg, self._pipe = cfg.deepfm, pipe
        self.checkpoint_dir: Path | None = None  # 由调用方设置
        self._model: DeepFM | None = None

    def _build(self) -> DeepFM:
        c, p = self._cfg, self._pipe
        return DeepFM(len(p.dense), [p.vocab_sizes[s] for s in p.sparse], c.embedding_dim, list(c.hidden), c.dropout)

    def _tensors(self, df: pl.DataFrame, target: str) -> TensorData:
        return to_tensors(df, self._pipe.dense, self._pipe.sparse, target)

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame, target: str, seed: int) -> DeepFMRanker:
        set_seed(seed)
        self._model = self._build()
        train_model(self._model, self._tensors(train, target), self._tensors(valid, target),
                    self._cfg, self.checkpoint_dir, seed)
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        # 标签不参与预测，用占位列
        data = self._tensors(df.with_columns(_y=pl.lit(0.0)), "_y")
        return predict(self._model, data, self._cfg.batch_size * 4)

    def save(self, path: Path) -> None:
        atomic_write(path / self.filename, lambda p: torch.save(self._model.state_dict(), p))
        (path / "last.pt").unlink(missing_ok=True)

    def load(self, path: Path) -> DeepFMRanker:
        f = path / self.filename
        if not f.exists():
            raise FileNotFoundError(f"{f} 不存在，请先运行 stage=valid")
        device = pick_device()
        self._model = self._build().to(device)
        self._model.load_state_dict(torch.load(f, map_location=device, weights_only=True))
        return self
