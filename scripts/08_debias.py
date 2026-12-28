"""训练或测试随机流量纠偏的各组。

用法：
    python scripts/08_debias.py profile=pure stage=valid   # 训练全部组与参数，只写随机验证段
    python scripts/08_debias.py profile=pure stage=test    # 只对选中的参数预测测试段，并做回放
"""
from __future__ import annotations

import sys

from feedrec.config import parse_cli
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir, load_manifest
from feedrec.quality.contracts import require_locked
from feedrec.rank.debias import test_debias, train_debias
from feedrec.rank.replay import run_replay


def main() -> None:
    cfg, args = parse_cli(sys.argv[1:])
    if args["stage"] not in ("valid", "test"):
        raise ValueError(f"stage 只能是 valid 或 test，收到 {args['stage']}")
    require_locked(cfg)
    load_manifest(cfg)
    pipe = FeaturePipeline.load(feature_dir(cfg) / "pipeline")
    if args["stage"] == "valid":
        train_debias(cfg, pipe)
        return
    test_debias(cfg, pipe)
    run_replay(cfg, pipe)


if __name__ == "__main__":
    main()
