"""生成随机流量的训练段、验证段特征与密度比权重。用法：python scripts/07_debias_data.py profile=pure

只读主特征，不改动它。本脚本用到 LightGBM，不能与训练脚本合并。
"""
from __future__ import annotations

import sys

from feedrec.config import parse_cli
from feedrec.features.debias import build_debias_features
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir
from feedrec.quality.contracts import require_locked
from feedrec.rank.density import build_weights


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    require_locked(cfg)
    build_debias_features(cfg)
    build_weights(cfg, FeaturePipeline.load(feature_dir(cfg) / "pipeline"))


if __name__ == "__main__":
    main()
