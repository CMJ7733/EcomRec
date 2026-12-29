"""由测试集结果生成 M4 报告与长度曲线图。用法：python scripts/15_report_m4.py profile=1k"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.eval.report_m4 import collect_m4, plot_spans, render_m4
from feedrec.utils.io import write_json, write_text


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    report = collect_m4(cfg)
    out = Path(cfg.report_dir)
    header = f"# M4 长序列与全库召回（{cfg.profile}）\n\n本文件由 `scripts/15_report_m4.py` 生成，请勿手改。\n\n"
    write_text(header + render_m4(report), out / "m4_sequence_recall.md")
    write_json(report, out / "m4_sequence_recall.json")
    plot_spans(report, out / "m4_spans.png")


if __name__ == "__main__":
    main()
