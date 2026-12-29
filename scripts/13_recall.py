"""全库召回的训练与测试。

用法：
    python scripts/13_recall.py profile=1k model=pop,itemcf stage=valid
    python scripts/13_recall.py profile=1k model=tt,tt_text,tt_hard stage=valid   # tt_text 需要先运行 12_text_vectors.py
    python scripts/13_recall.py profile=1k model=pop,itemcf,tt,tt_text,tt_hard stage=test
"""
from __future__ import annotations

import sys

from feedrec.config import parse_cli
from feedrec.eval.m4_runs import RECALL_BASELINES, RECALL_MODELS, recall_seeds
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir, load_manifest
from feedrec.quality.contracts import require_locked
from feedrec.recall.baselines import run_baseline
from feedrec.recall.data import Corpus


def main() -> None:
    cfg, args = parse_cli(sys.argv[1:])
    models, stage = args["model"].split(","), args["stage"]
    if stage not in ("valid", "test"):
        raise ValueError(f"stage 只能是 valid 或 test，收到 {stage}")
    if unknown := set(models) - set(RECALL_MODELS):
        raise ValueError(f"未知召回模型：{sorted(unknown)}，可选 {list(RECALL_MODELS)}")
    require_locked(cfg)
    load_manifest(cfg)
    pipe = FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False)
    corpus = Corpus.build(cfg, pipe, stage)
    for model in models:
        if model in RECALL_BASELINES:
            run_baseline(cfg, corpus, model, stage)
    towers = [m for m in models if m not in RECALL_BASELINES]
    if towers:
        from feedrec.recall.two_tower import RecallData, run_two_tower

        data = RecallData(cfg, pipe, stage, corpus)
        for model in towers:
            for seed in recall_seeds(cfg, model):
                run_two_tower(data, model, seed, stage)


if __name__ == "__main__":
    main()
