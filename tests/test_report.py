from __future__ import annotations

import json
import subprocess

import numpy as np
import polars as pl
import pytest

from feedrec.config import load_config
from feedrec.eval import results
from feedrec.eval.report import render_report
from feedrec.eval.results import evaluate, git_sha, is_done, run_dir, save_predictions, save_run
from feedrec.features.store import write_manifest

MODELS = ["popularity", "good"]


def _write(cfg, model, target, seed, noise, split="test_biased", y=None):
    rng = np.random.default_rng(7)
    user = np.repeat(np.arange(80), 20)
    label = rng.integers(0, 2, user.size) if y is None else y
    score = np.clip(label * 0.3 + 0.35 + np.random.default_rng(seed + 1).normal(0, noise, user.size), 0, 1)
    pred = pl.DataFrame({"user_id": user, "date": 0, "y": label, "score": score})
    d = run_dir(cfg, model, target, seed)
    save_predictions(d, split, pred)
    save_run(cfg, d, {"model": model, "target": target, "seed": seed}, split, evaluate(pred))
    return d


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "git_sha", lambda: "abc1234")
    c = load_config("smoke", [f"work_dir={tmp_path}", "targets=[long_view]"])
    write_manifest(c, "build0")
    for seed in c.seeds:
        for m in MODELS:
            _write(c, m, "long_view", seed, noise=0.2, split="valid")
        _write(c, "popularity", "long_view", seed, noise=2.0)
        _write(c, "good", "long_view", seed, noise=0.2)
    return c


def test_valid_split_is_rejected(cfg):
    with pytest.raises(ValueError, match="valid"):
        render_report(cfg, "valid", MODELS, "popularity")


def test_report_content(cfg):
    md = render_report(cfg, "test_biased", MODELS, "popularity")
    assert "abc1234" in md and "test_biased" in md and "42" in md and "2026" in md
    assert "无显著差异" not in md


def test_insignificant_difference_is_flagged(cfg):
    for seed in cfg.seeds:
        _write(cfg, "same", "long_view", seed, noise=2.0, split="valid")
        _write(cfg, "same", "long_view", seed, noise=2.0)
    assert "无显著差异" in render_report(cfg, "test_biased", ["popularity", "same"], "popularity")


def test_missing_seed_is_listed(cfg):
    d = run_dir(cfg, "good", "long_view", 2026)
    (d / "result.json").unlink()
    with pytest.raises(FileNotFoundError, match="good-long_view-s2026"):
        render_report(cfg, "test_biased", MODELS, "popularity")


def test_nan_is_dash(cfg):
    for m in MODELS:
        for seed in cfg.seeds:
            _write(cfg, m, "long_view", seed, 0.2, y=np.zeros(1600, dtype=int))
    row = next(x for x in render_report(cfg, "test_biased", MODELS, "popularity").splitlines()
               if x.startswith("| good"))
    assert "—" in row and "nan" not in row


def test_mixed_commits_rejected(cfg, monkeypatch):
    monkeypatch.setattr(results, "git_sha", lambda: "fff9999")
    _write(cfg, "good", "long_view", 42, 0.2)
    with pytest.raises(ValueError, match="提交"):
        render_report(cfg, "test_biased", MODELS, "popularity")


def test_is_done_per_split(cfg):
    d = run_dir(cfg, "good", "long_view", 42)
    assert is_done(d, "test_biased") and not is_done(d, "test_random")
    json.loads((d / "result.json").read_text(encoding="utf-8"),
               parse_constant=lambda c: pytest.fail(f"非法 JSON 常量 {c}"))


def test_git_sha_marks_dirty(tmp_path):
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / "f").write_text("1")
    git("add", "f")
    git("commit", "-m", "x")
    assert not git_sha(tmp_path).endswith("-dirty")
    (tmp_path / "f").write_text("2")
    assert git_sha(tmp_path).endswith("-dirty")


def test_mlflow_failure_does_not_lose_results(tmp_path, monkeypatch):
    """Drive 上的 SQLite 可能被锁；MLflow 只是副本，不能让已算完的结果中断流程"""
    import mlflow

    def boom(*a, **k):
        raise OSError("database is locked")

    monkeypatch.setattr(mlflow, "set_experiment", boom)
    c = load_config("smoke", [f"work_dir={tmp_path}"])
    write_manifest(c, "build0")
    assert is_done(_write(c, "good", "long_view", 42, 0.2), "test_biased")


def test_model_trained_on_mixed_commits_rejected(cfg, monkeypatch):
    monkeypatch.setattr(results, "git_sha", lambda: "old0000")
    _write(cfg, "good", "long_view", 42, 0.2, split="valid")
    with pytest.raises(ValueError, match="good.*训练"):
        render_report(cfg, "test_biased", MODELS, "popularity")


def test_training_commit_is_shown(cfg, monkeypatch):
    monkeypatch.setattr(results, "git_sha", lambda: "old0000")
    for seed in cfg.seeds:
        _write(cfg, "good", "long_view", seed, 0.2, split="valid")
    assert "old0000" in render_report(cfg, "test_biased", MODELS, "popularity")


def test_tuning_one_model_keeps_other_runs(cfg):
    tuned = load_config("smoke", [f"work_dir={cfg.work_dir}", "lgb.num_leaves=7", "n_boot=9", "seeds=[1]"])
    assert run_dir(tuned, "deepfm", "long_view", 42) == run_dir(cfg, "deepfm", "long_view", 42)
    assert run_dir(tuned, "lgb", "long_view", 42) != run_dir(cfg, "lgb", "long_view", 42)
