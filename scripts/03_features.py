"""构建特征并运行数据契约。用法：python scripts/03_features.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from feedrec.config import parse_cli
from feedrec.data.labels import add_labels
from feedrec.data.schema import TARGETS
from feedrec.data.split import assign_split
from feedrec.features.pipeline import INPUT_COLUMNS, build_pipeline
from feedrec.features.store import feature_dir, fingerprint, write_manifest
from feedrec.quality.contracts import (
    check_feature_columns,
    check_parity,
    check_rolling_integrity,
    check_temporal_disjoint,
    require_locked,
)
from feedrec.utils.io import read_parquet, write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

# 输出名 → (切分, 是否随机流量)
OUTPUTS = {"train": ("train", 0), "valid": ("valid", 0), "test_biased": ("test", 0), "test_random": ("test", 1)}


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    require_locked(cfg)
    work = Path(cfg.work_dir)
    df = assign_split(read_parquet(work / "interim" / "log.parquet"), cfg)
    check_temporal_disjoint(df)
    df = add_labels(df, list(cfg.single_column_tabs))
    users, videos = (read_parquet(work / "interim" / f"{n}.parquet") for n in ("users", "videos"))

    pipe = build_pipeline(cfg, df, users, videos)
    check_feature_columns(pipe.dense + pipe.sparse)
    sample = df.filter(pl.col("split") != "warmup").sample(20, seed=0)
    check_rolling_integrity(pipe, df.filter(pl.col("is_rand") == 0), sample)
    check_parity(pipe, sample)
    log.info("数据契约全部通过")

    out = feature_dir(cfg)
    (out / "manifest.json").unlink(missing_ok=True)  # 重建期间视为不完整
    pipe.save(out / "pipeline")
    for name, (split, rand) in OUTPUTS.items():
        rows = df.filter((pl.col("split") == split) & (pl.col("is_rand") == rand))
        write_parquet(pipe.transform(rows.select(*INPUT_COLUMNS, "time_ms", *TARGETS)), out / f"{name}.parquet")
        log.info(f"{name}：{rows.height:,} 条")
    write_manifest(cfg, fingerprint(out))


if __name__ == "__main__":
    main()
