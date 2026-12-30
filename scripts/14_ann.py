"""比较 Faiss HNSW 与精确检索。用法：python scripts/14_ann.py profile=1k

读取 13_recall.py model=tt stage=test 存下的向量。耗时与所用机器有关，结果中记录了 CPU 型号。
"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.eval.m4_runs import recall_run_dir
from feedrec.recall.ann import run_ann
from feedrec.utils.git import git_sha


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    source = recall_run_dir(cfg, "tt", cfg.seeds[0])
    run_ann(source, Path(cfg.work_dir) / "ann" / "ann.json", max(cfg.recall.ks), cfg.recall.ann, git_sha())


if __name__ == "__main__":
    main()
