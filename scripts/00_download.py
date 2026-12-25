"""下载并解压 KuaiRand-Pure 与类目表。用法：python scripts/00_download.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.data.download import fetch_all


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    fetch_all(Path(cfg.work_dir) / "raw")


if __name__ == "__main__":
    main()
