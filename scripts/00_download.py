"""下载并解压 KuaiRand-Pure 与类目表。用法：python scripts/00_download.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.data.download import FILES, download, extract


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    raw = Path(cfg.work_dir) / "raw"
    for name, (url, md5) in FILES.items():
        download(url, raw / name, md5)
    extract(raw / "KuaiRand-Pure.tar.gz", raw)


if __name__ == "__main__":
    main()
