"""实验结果记录：预测文件 + result.json + MLflow"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import polars as pl
from omegaconf import DictConfig

from feedrec.config import digest
from feedrec.eval.rank_metrics import (
    compute_auc,
    compute_logloss,
    gauc,
    user_day_auc,
    valid_user_ratio,
)
from feedrec.features.store import load_manifest
from feedrec.utils.io import write_json, write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]


def git_sha(repo: Path = REPO_ROOT) -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + (
        "-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def run_hash(cfg: DictConfig, model: str) -> str:
    """只包含影响该模型的内容：特征构建与它自己的超参数。调一个模型不会作废其他模型"""
    return digest({"features": load_manifest(cfg)["build_id"], "params": cfg.get(model)})


def run_dir(cfg: DictConfig, model: str, target: str, seed: int) -> Path:
    return Path(cfg.work_dir) / "runs" / f"{model}-{target}-s{seed}-{run_hash(cfg, model)}"


def save_predictions(path: Path, split: str, pred: pl.DataFrame) -> None:
    """pred 列：user_id, date, y, score"""
    write_parquet(pred.select("user_id", "date", "y", "score"), path / f"pred_{split}.parquet")


def load_predictions(path: Path, split: str) -> pl.DataFrame:
    return pl.read_parquet(path / f"pred_{split}.parquet")


def evaluate(pred: pl.DataFrame) -> dict[str, float]:
    y, s, u, d = (pred[c].to_numpy() for c in ("y", "score", "user_id", "date"))
    table = user_day_auc(y, s, u, d)
    return {
        "gauc": gauc(table), "gauc_group": gauc(table, "group"), "auc": compute_auc(y, s),
        "logloss": compute_logloss(y, s), "valid_user_ratio": valid_user_ratio(y, u, d),
        "positive_rate": float(y.mean()), "n": int(y.size),
    }


def load_result(path: Path) -> dict | None:
    f = path / "result.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def is_done(path: Path, split: str) -> bool:
    result = load_result(path)
    return bool(result and split in result["metrics"] and (path / f"pred_{split}.parquet").exists())


def save_run(cfg: DictConfig, path: Path, meta: dict, split: str, metrics: dict[str, float]) -> None:
    """追加某个切分的指标。每个切分单独记录提交号，因为训练与测试是分两次运行的"""
    sha = git_sha()
    result = load_result(path) or {"meta": {**meta, "run_hash": path.name.rsplit("-", 1)[-1]}, "metrics": {}}
    clean = {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in metrics.items()}
    result["metrics"][split] = {**clean, "git_sha": sha}
    write_json(result, path / "result.json")

    try:
        _log_mlflow(cfg, f"{path.name}-{split}", {**result["meta"], "split": split, "git_sha": sha}, clean)
    except Exception as e:  # result.json 才是准绳，MLflow 只是便于浏览的副本
        log.warning(f"MLflow 记录失败，结果已保存在 {path}：{e}")


def _log_mlflow(cfg: DictConfig, name: str, params: dict, metrics: dict) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # 必须在导入 mlflow 之前
    import mlflow

    store = Path(cfg.work_dir).resolve() / "mlruns"
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_experiment(f"feedrec-{cfg.profile}")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
