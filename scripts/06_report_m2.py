"""由测试集结果生成 M2 消融报告。用法：python scripts/06_report_m2.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.eval.report_m2 import collect_m2, render_m2
from feedrec.utils.io import write_json, write_text


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    report = collect_m2(cfg)
    out = Path(cfg.report_dir)
    header = f"# M2 消融（{cfg.profile}）\n\n本文件由 `scripts/06_report_m2.py` 生成，请勿手改。\n\n"
    write_text(header + render_m2(report), out / "m2_ablation.md")
    write_json(report, out / "m2_ablation.json")


if __name__ == "__main__":
    main()
