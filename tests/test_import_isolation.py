"""进程隔离与原子写测试"""
from __future__ import annotations

import subprocess
import sys

import polars as pl
import pytest

from feedrec.utils.io import write_json, write_parquet


def _modules_after(stmt: str) -> set[str]:
    out = subprocess.run(
        [sys.executable, "-c", f"{stmt}; import sys; print(' '.join(sys.modules))"],
        capture_output=True, text=True, check=True,
    ).stdout
    return set(out.split())


def test_lgb_path_does_not_import_torch():
    mods = _modules_after(
        "import feedrec.rank.lgb, feedrec.eval.rank_metrics, feedrec.utils.seed, feedrec.utils.io"
    )
    assert "torch" not in mods


def test_deepfm_path_does_not_import_lightgbm():
    assert "lightgbm" not in _modules_after("import feedrec.rank.deepfm, feedrec.rank.trainer")


def test_write_parquet_is_atomic(tmp_path, monkeypatch):
    def partial_write(self, path, *a, **k):
        with open(path, "wb") as f:
            f.write(b"half")
        raise OSError("断开")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", partial_write)
    with pytest.raises(OSError):
        write_parquet(pl.DataFrame({"a": [1]}), tmp_path / "x.parquet")
    assert not (tmp_path / "x.parquet").exists()


def test_write_json_roundtrip(tmp_path):
    write_json({"指标": 0.5}, tmp_path / "a" / "b.json")
    assert "指标" in (tmp_path / "a" / "b.json").read_text(encoding="utf-8")


def test_m2_report_does_not_import_torch():
    assert "torch" not in _modules_after("import feedrec.eval.report_m2, feedrec.features.store")


def test_density_does_not_import_torch():
    assert "torch" not in _modules_after("import feedrec.rank.density")


def test_m3_report_imports_neither_torch_nor_lightgbm():
    assert not {"torch", "lightgbm"} & _modules_after("import feedrec.eval.report_m3")


def test_m4_data_path_imports_neither_torch_nor_lightgbm():
    assert not {"torch", "lightgbm"} & _modules_after("import feedrec.features.sequence, feedrec.recall.data, feedrec.recall.baselines")


def test_ann_imports_no_other_openmp_library():
    assert not {"torch", "lightgbm", "sklearn"} & _modules_after("import feedrec.recall.ann")


def test_ann_script_imports_no_other_openmp_library():
    """脚本还要找运行目录、读提交号，这些依赖同样不能带入 torch 或 LightGBM"""
    code = "import runpy; runpy.run_path('scripts/14_ann.py', run_name='x')"
    assert not {"torch", "lightgbm", "sklearn"} & _modules_after(code)


def test_m4_report_imports_neither_torch_lightgbm_nor_faiss():
    assert not {"torch", "lightgbm", "faiss"} & _modules_after("import feedrec.eval.report_m4")
