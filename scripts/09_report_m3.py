"""由测试集结果生成 M3 报告与名次对比图。用法：python scripts/09_report_m3.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.eval.report_m3 import collect_m3, plot_ranks, render_m3
from feedrec.utils.io import write_json, write_text


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    report = collect_m3(cfg)
    out = Path(cfg.report_dir)
    header = f"# M3 随机流量纠偏（{cfg.profile}）\n\n本文件由 `scripts/09_report_m3.py` 生成，请勿手改。\n\n"
    write_text(header + render_m3(report), out / "m3_debias.md")
    write_json(report, out / "m3_debias.json")
    plot_ranks(report, out / "m3_ranks.png")


if __name__ == "__main__":
    main()
