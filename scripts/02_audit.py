"""数据审计。用法：python scripts/02_audit.py profile=pure

确认结果后，把单列 tab 写入 configs/<profile>.yaml，并设 split_locked: true。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.data.audit import render_audit, run_audit
from feedrec.data.audit_m4 import render_audit_m4, run_audit_m4
from feedrec.data.split import assign_split
from feedrec.utils.io import read_parquet, write_json, write_text


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    interim = Path(cfg.work_dir) / "interim"
    log = read_parquet(interim / "log.parquet")
    result = run_audit(log, cfg)
    stats = interim / "clean_stats.json"
    result["cleaning"] = json.loads(stats.read_text(encoding="utf-8"))
    text = render_audit(result)
    if cfg.audit_m4:
        videos, captions = (read_parquet(interim / f"{n}.parquet") for n in ("videos", "captions"))
        result["m4"] = run_audit_m4(assign_split(log, cfg), videos, captions, cfg)
        text += "\n" + render_audit_m4(result["m4"])
    out = Path(cfg.report_dir)
    write_json(result, out / f"audit_{cfg.profile}.json")
    write_text(text, out / f"audit_{cfg.profile}.md")


if __name__ == "__main__":
    main()
