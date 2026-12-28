"""M2 的损失函数。out 为网络输出 (批, 输出数)，统一转 float32 计算，不受混合精度影响"""
from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812


def masked_bce(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """各目标在自己有定义的样本上取平均，再等权相加。y 中的 nan 表示该目标无定义"""
    mask = ~y.isnan()
    loss = F.binary_cross_entropy_with_logits(out.float(), y.nan_to_num(), reduction="none") * mask
    return (loss.sum(0) / mask.sum(0).clamp(min=1)).sum()


def weighted_bce(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """y 最后一列为样本权重，其余列同 masked_bce；按有定义样本的权重之和归一"""
    y, w = y[:, :-1], y[:, -1:]
    w = w * ~y.isnan()
    loss = F.binary_cross_entropy_with_logits(out.float(), y.nan_to_num(), reduction="none") * w
    return (loss.sum(0) / w.sum(0).clamp(min=1e-12)).sum()


def log_mse(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """y 为播放秒数"""
    return F.mse_loss(out.float().squeeze(-1), torch.log1p(y))


def wlr_loss(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """加权逻辑回归。y 两列为（is_click，播放秒数）：正样本按秒数加权，负样本权重为 1"""
    logit, click, seconds = out.float().squeeze(-1), y[:, 0], y[:, 1]
    return -(click * seconds * F.logsigmoid(logit) + (1 - click) * F.logsigmoid(-logit)).mean()


def quantile_mse(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """y 为同时长桶内的播放时长分位"""
    return F.mse_loss(torch.sigmoid(out.float().squeeze(-1)), y)
