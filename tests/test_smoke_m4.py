"""M4 全链路冒烟。单独一个文件，便于与 M1–M3 的冒烟并行"""
from __future__ import annotations

from test_smoke import _notebook_code, _smoke


def test_m4_smoke_end_to_end_and_resumable(tmp_path):
    r = _smoke(tmp_path, "part=m4")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "## M4：历史长度" in (tmp_path / "reports/audit_smoke.md").read_text(encoding="utf-8")
    md = (tmp_path / "reports/m4_sequence_recall.md").read_text(encoding="utf-8")
    assert "序列主结论" in md and "召回主结论" in md and "nan" not in md and "None" not in md
    assert (tmp_path / "reports/m4_spans.png").exists()

    done = [*tmp_path.glob("runs/seq*/net.pt"), *tmp_path.glob("runs/rc_*/pred_*.parquet"),
            *tmp_path.glob("features/*/text/part-*.npy"), *tmp_path.glob("ann/ann.json")]
    assert len(done) == 5 * 2 + (2 + 3 * 2) * 2 + 3 + 1
    before = [f.stat().st_mtime_ns for f in done]
    r = _smoke(tmp_path, "part=m4")
    assert r.returncode == 0, r.stderr[-3000:]
    assert [f.stat().st_mtime_ns for f in done] == before  # 全部跳过


def test_m4_notebook_only_calls_scripts():
    code = _notebook_code("colab_m4.ipynb")
    assert "import torch" not in code and "!python" not in code and "CONFIRM_TEST = False" in code
    names = ("00_download", "01_prepare", "02_audit", "03_features", "10_sequence_data", "11_sequence", "12_text_vectors",
             "13_recall", "14_ann", "15_report_m4")
    assert all(f"scripts/{n}.py" in code for n in names)
    assert "feedrec-1k" in code and 'MyDrive/feedrec"' not in code  # 不能写进 Pure 的目录
    before, after = code.split("assert CONFIRM_TEST")
    assert "stage=test" not in before and "stage=valid" not in after
    assert before.index("split_locked") < before.index("scripts/03_features.py")
