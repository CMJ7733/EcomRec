"""随机种子。不主动导入 torch，保证 LightGBM 进程中没有 torch"""
from __future__ import annotations

import random
import sys

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)  # 同时覆盖 CUDA 与 MPS
