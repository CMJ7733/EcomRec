"""编码视频文案。用法：python scripts/12_text_vectors.py profile=1k

第一块完成后日志会给出预计总时长。中断后重跑只补未完成的块。需要 pip install -e ".[text]"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from feedrec.config import parse_cli
from feedrec.data.split import split_bounds
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir, load_manifest
from feedrec.features.text import build_text_vectors, make_encoder
from feedrec.quality.contracts import require_locked
from feedrec.recall.data import build_library
from feedrec.utils.io import read_parquet


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    require_locked(cfg)
    load_manifest(cfg)
    log = read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet")
    library = build_library(log, FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False))
    past = log.filter((pl.col("is_rand") == 0) & (pl.col("date") <= split_bounds(cfg, "train")[1]))
    fit_items = library.join(past, on="video_id", how="semi")["item"].to_numpy()
    build_text_vectors(cfg, library, fit_items, make_encoder(cfg))


if __name__ == "__main__":
    main()
