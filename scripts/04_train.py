"""训练或测试一个模型的全部目标与种子。

用法：
    python scripts/04_train.py profile=pure model=lgb stage=valid   # 训练，只写验证指标
    python scripts/04_train.py profile=pure model=lgb stage=test    # 用已训练的模型预测测试集
    python scripts/04_train.py profile=pure model=single,mmoe stage=valid   # M2 网络可一次写多个
"""
from __future__ import annotations

import sys

from feedrec.config import parse_cli
from feedrec.eval.results import MTL_MODELS, WATCH_MODELS
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir, load_manifest
from feedrec.quality.contracts import require_locked
from feedrec.rank.run import feature_loader, run_one


def main() -> None:
    cfg, args = parse_cli(sys.argv[1:])
    models = args["model"].split(",")
    is_net = [m in (*MTL_MODELS, *WATCH_MODELS) for m in models]
    if len(models) > 1 and not all(is_net):
        raise ValueError(f"只有 M2 网络可以一次写多个：{models}")
    require_locked(cfg)
    load_manifest(cfg)
    pipe = FeaturePipeline.load(feature_dir(cfg) / "pipeline")
    load_split = feature_loader(cfg)
    if all(is_net):
        from feedrec.rank.net_run import run_net  # 会导入 torch，不能与 LightGBM 同进程

        for model in models:
            for seed in cfg.seeds:
                run_net(cfg, pipe, load_split, model, seed, args["stage"])
        return
    for target in cfg.targets:
        for seed in cfg.seeds:
            run_one(cfg, pipe, load_split, args["model"], target, seed, args["stage"])


if __name__ == "__main__":
    main()
