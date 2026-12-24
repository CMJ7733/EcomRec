"""由测试集结果生成报告。用法：python scripts/05_report.py profile=pure"""
from __future__ import annotations

import sys
from pathlib import Path

from feedrec.config import parse_cli
from feedrec.eval.report import TEST_SPLITS, collect_report, render
from feedrec.utils.io import write_json, write_text

MODELS = ["popularity", "lgb", "deepfm"]


def main() -> None:
    cfg, _ = parse_cli(sys.argv[1:])
    reports = [collect_report(cfg, split, MODELS, "popularity") for split in TEST_SPLITS]
    out = Path(cfg.report_dir)
    header = f"# M1 基线（{cfg.profile}）\n\n本文件由 `scripts/05_report.py` 生成，请勿手改。\n\n"
    write_text(header + "\n".join(render(r) for r in reports), out / "m1_baselines.md")
    write_json(reports, out / "m1_baselines.json")


if __name__ == "__main__":
    main()
