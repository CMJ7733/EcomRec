"""生成随机流量的训练段、验证段特征与密度比权重。用法：python scripts/07_debias_data.py profile=pure

只读主特征，不改动它。最后检查回放的前提（视频时长唯一、随机曝光近似均匀），只用曝光次数，不读测试标签。
本脚本用到 LightGBM，不能与训练脚本合并。
"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.data.split import assign_split
from feedrec.eval.replay import randomness_check
from feedrec.features.debias import build_debias_features
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir
from feedrec.quality.contracts import require_locked
from feedrec.rank.density import build_weights
from feedrec.utils.io import read_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    require_locked(cfg)
    build_debias_features(cfg)
    build_weights(cfg, FeaturePipeline.load(feature_dir(cfg) / "pipeline"))
    exposures = read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet").select("video_id", "date", "is_rand", "duration_ms")
    log.info(f"回放前提：{randomness_check(assign_split(exposures, cfg))}")


if __name__ == "__main__":
    main()
