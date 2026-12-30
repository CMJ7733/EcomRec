"""下载并解压 cfg.dataset 与补充表。用法：python scripts/00_download.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.data.download import dataset_files, fetch_all


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    fetch_all(Path(cfg.raw_dir or Path(cfg.work_dir) / "raw"), dataset_files(cfg.dataset))


if __name__ == "__main__":
    main()
