"""数据审计。用法：python scripts/02_audit.py profile=pure

确认结果后，把单列 tab 写入 configs/<profile>.yaml，并设 split_locked: true。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.data.audit import render_audit, run_audit
from feedrec.utils.io import read_parquet, write_json, write_text


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    result = run_audit(read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet"), cfg)
    stats = Path(cfg.work_dir) / "interim" / "clean_stats.json"
    result["cleaning"] = json.loads(stats.read_text(encoding="utf-8"))
    out = Path(cfg.report_dir)
    write_json(result, out / f"audit_{cfg.profile}.json")
    write_text(render_audit(result), out / f"audit_{cfg.profile}.md")


if __name__ == "__main__":
    main()
