"""训练或测试不同历史长度的序列模型。

用法：
    python scripts/11_sequence.py profile=1k stage=valid   # 训练全部组，并做打乱检验
    python scripts/11_sequence.py profile=1k stage=test    # 用已训练的模型预测测试集
"""
from __future__ import annotations

import sys
import time

from feedrec.config import parse_cli
from feedrec.eval.m4_runs import seq_variants
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir, load_manifest
from feedrec.quality.contracts import require_locked
from feedrec.rank.sequence import SeqData, placebo, run_sequence
from feedrec.utils.logger import get_logger

log = get_logger(__name__)


def main() -> None:
    cfg, args = parse_cli(sys.argv[1:])
    if args["stage"] not in ("valid", "test"):
        raise ValueError(f"stage 只能是 valid 或 test，收到 {args['stage']}")
    require_locked(cfg)
    load_manifest(cfg)
    data = SeqData(cfg, FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False))
    variants = seq_variants(cfg)
    checked = {min(cfg.seq.spans)}  # 打乱检验只比较同一长度的前一天与实时两组
    for seed in cfg.seeds:
        for variant in variants:
            start = time.time()
            run_sequence(data, variant, seed, args["stage"])
            if args["stage"] == "valid" and variant.span in checked:
                placebo(data, variant, seed)
            log.info(f"{variant.name} s{seed} 用时 {(time.time() - start) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
