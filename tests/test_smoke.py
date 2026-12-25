from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _smoke(work):
    return subprocess.run(
        [sys.executable, "scripts/run_smoke.py", f"work_dir={work}", "targets=[long_view]"],
        cwd=ROOT, capture_output=True, text=True)


def test_smoke_end_to_end_and_resumable(tmp_path):
    r = _smoke(tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    md = (tmp_path / "reports/m1_baselines.md").read_text(encoding="utf-8")
    for text in ("popularity", "lgb", "deepfm", "test_biased", "test_random", "95% CI"):
        assert text in md
    assert (tmp_path / "reports/audit_smoke.md").exists()
    m2 = (tmp_path / "reports/m2_ablation.md").read_text(encoding="utf-8")
    assert "融合 - 最佳单路" in m2 and "nan" not in m2 and "None" not in m2

    models = list(tmp_path.glob("runs/deepfm-*/deepfm.pt"))
    assert len(models) == 2
    before = [m.stat().st_mtime_ns for m in models]
    assert _smoke(tmp_path).returncode == 0
    assert [m.stat().st_mtime_ns for m in models] == before  # 特征重建后内容相同，不重训

    # 不重建特征就跑消融，必须报错而不是复用旧特征
    r = subprocess.run(
        [sys.executable, "scripts/04_train.py", "profile=smoke", f"work_dir={tmp_path}", "model=lgb",
         "stage=valid", "features.use_user_table=true"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "03_features" in r.stderr + r.stdout


def _notebook_code(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_m2_notebook_only_calls_scripts():
    code = _notebook_code("colab_m2.ipynb")
    assert "import torch" not in code and "!python" not in code and "CONFIRM_TEST = False" in code
    assert "scripts/04_train.py" in code and "scripts/06_report_m2.py" in code
    # 重建特征或重跑 M1 会使已有结果失效
    assert not any(s in code for s in ("01_prepare", "03_features.py {", "05_report", "deepfm"))


def test_notebook_only_calls_scripts():
    code = _notebook_code("colab_runner.ipynb")
    assert "import torch" not in code and "lightgbm" not in code
    assert "!python" not in code  # 失败必须中断，不能继续显示旧结果
    assert "CONFIRM_TEST = False" in code
    for i, name in enumerate(["download", "prepare", "audit", "features", "train", "report"]):
        assert f"scripts/0{i}_{name}.py" in code
