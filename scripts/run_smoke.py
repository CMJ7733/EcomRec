"""用合成数据跑通全链路。用法：python scripts/run_smoke.py [work_dir=...] [配置覆盖...]"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from feedrec.data.synthetic import make_synthetic

SCRIPTS = Path(__file__).resolve().parent
MODELS = ("popularity", "lgb", "deepfm")
M2_MODELS = "single,mmoe,mmoe_tab,ple,wt_log,wt_wlr,wt_d2q"


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    work = Path(args.pop("work_dir", "work/smoke"))
    common = ["profile=smoke", f"work_dir={work}", f"report_dir={work / 'reports'}",
              *(f"{k}={v}" for k, v in args.items())]
    make_synthetic(work / "raw")
    steps = [["01_prepare.py"], ["02_audit.py"], ["03_features.py"]]
    steps += [["04_train.py", f"model={m}", f"stage={s}"] for s in ("valid", "test") for m in MODELS]
    steps += [["05_report.py"]]
    steps += [["04_train.py", f"model={M2_MODELS}", f"stage={s}"] for s in ("valid", "test")]
    steps += [["06_report_m2.py"], ["07_debias_data.py"]]
    steps += [["08_debias.py", f"stage={s}"] for s in ("valid", "test")]
    steps += [["09_report_m3.py"]]
    # 每一步独立进程：LightGBM 与 torch 不共存，也与 Colab 上的运行方式一致
    for script, *extra in steps:
        subprocess.run([sys.executable, str(SCRIPTS / script), *common, *extra], check=True)


if __name__ == "__main__":
    main()
