"""生成行为序列的事件表与样本指针。用法：python scripts/10_sequence_data.py profile=1k

只读主特征，不改动它。写入前核对截止点，历史中混入当天或之后的行为时终止。
"""
from __future__ import annotations

import sys

from feedrec.config import parse_cli
from feedrec.features.sequence import build_sequence_data
from feedrec.quality.contracts import require_locked


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    require_locked(cfg)
    build_sequence_data(cfg)


if __name__ == "__main__":
    main()
