"""用合成数据跑通全链路。用法：python scripts/run_smoke.py [part=m123|m4|all] [work_dir=...] [配置覆盖...]"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from feedrec.data.synthetic import make_synthetic

SCRIPTS = Path(__file__).resolve().parent
MODELS = ("popularity", "lgb", "deepfm")
M2_MODELS = "single,mmoe,mmoe_tab,ple,wt_log,wt_wlr,wt_d2q"
RECALL = "pop,itemcf,tt,tt_text,tt_hard"


def _m123() -> list[list[str]]:
    steps = [["04_train.py", f"model={m}", f"stage={s}"] for s in ("valid", "test") for m in MODELS]
    steps += [["05_report.py"]]
    steps += [["04_train.py", f"model={M2_MODELS}", f"stage={s}"] for s in ("valid", "test")]
    steps += [["06_report_m2.py"], ["07_debias_data.py"]]
    steps += [["08_debias.py", f"stage={s}"] for s in ("valid", "test")]
    return [*steps, ["09_report_m3.py"]]


def _m4() -> list[list[str]]:
    steps = [["10_sequence_data.py"], ["11_sequence.py", "stage=valid"], ["12_text_vectors.py"]]
    steps += [["13_recall.py", f"model={RECALL}", "stage=valid"], ["11_sequence.py", "stage=test"]]
    return [*steps, ["13_recall.py", f"model={RECALL}", "stage=test"], ["14_ann.py"], ["15_report_m4.py"]]


PARTS = {"m123": _m123, "m4": _m4, "all": lambda: _m123() + _m4()}


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    work, part = Path(args.pop("work_dir", "work/smoke")), args.pop("part", "all")
    common = ["profile=smoke", f"work_dir={work}", f"report_dir={work / 'reports'}",
              *(f"{k}={v}" for k, v in args.items())]
    make_synthetic(work / "raw")
    steps = [["01_prepare.py"], ["02_audit.py", "audit_m4=true"], ["03_features.py"], *PARTS[part]()]
    # 每一步独立进程：LightGBM、torch、faiss 不共存，也与 Colab 上的运行方式一致
    for script, *extra in steps:
        subprocess.run([sys.executable, str(SCRIPTS / script), *common, *extra], check=True)


if __name__ == "__main__":
    main()
