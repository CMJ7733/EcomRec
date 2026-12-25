"""训练或测试一个模型的全部目标与种子。

用法：
    python scripts/04_train.py profile=pure model=lgb stage=valid   # 训练，只写验证指标
    python scripts/04_train.py profile=pure model=lgb stage=test    # 用已训练的模型预测测试集
"""
from __future__ import annotations

import sys

from feedrec.config import parse_cli
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir, load_manifest
from feedrec.quality.contracts import require_locked
from feedrec.rank.run import feature_loader, run_one


def main() -> None:
    cfg, args = parse_cli(sys.argv[1:])
    require_locked(cfg)
    load_manifest(cfg)
    pipe = FeaturePipeline.load(feature_dir(cfg) / "pipeline")
    load_split = feature_loader(cfg)
    for target in cfg.targets:
        for seed in cfg.seeds:
            run_one(cfg, pipe, load_split, args["model"], target, seed, args["stage"])


if __name__ == "__main__":
    main()
