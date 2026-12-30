"""原始 CSV → interim/*.parquet。用法：python scripts/01_prepare.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.data.convert import convert_raw
from feedrec.utils.io import write_json


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    work = Path(cfg.work_dir)
    stats = convert_raw(Path(cfg.raw_dir or work / "raw"), work / "interim", cfg.dataset)
    write_json(stats, work / "interim" / "clean_stats.json")


if __name__ == "__main__":
    main()
