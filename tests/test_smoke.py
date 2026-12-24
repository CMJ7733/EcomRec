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

    models = list(tmp_path.glob("runs/deepfm-*/deepfm.pt"))
    assert len(models) == 2
    before = [m.stat().st_mtime_ns for m in models]
    assert _smoke(tmp_path).returncode == 0
    assert [m.stat().st_mtime_ns for m in models] == before


def test_notebook_only_calls_scripts():
    nb = json.loads((ROOT / "notebooks/colab_runner.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "import torch" not in code and "lightgbm" not in code
    for i, name in enumerate(["download", "prepare", "audit", "features", "train", "report"]):
        assert f"scripts/0{i}_{name}.py" in code
