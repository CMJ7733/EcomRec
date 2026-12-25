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

MTL_MODELS = ("single", "mmoe", "mmoe_tab", "ple")
WATCH_MODELS = ("wt_log", "wt_wlr", "wt_d2q")


def git_sha(repo: Path = REPO_ROOT) -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + (
        "-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def model_params(cfg: DictConfig, model: str) -> object:
    """影响该模型的超参数。M1 模型的返回值不能变，否则已有运行会全部失效"""
    if model in WATCH_MODELS:
        return {"net": cfg.net, "own": cfg.single, "watch": cfg.watch}
    if model in MTL_MODELS:
        return {"net": cfg.net, "own": cfg.mmoe if model == "mmoe_tab" else cfg[model]}
    return cfg.get(model)


def run_hash(cfg: DictConfig, model: str) -> str:
    """只包含影响该模型的内容：特征构建与它自己的超参数。调一个模型不会作废其他模型"""
    return digest({"features": load_manifest(cfg)["build_id"], "params": model_params(cfg, model)})


def run_dir(cfg: DictConfig, model: str, target: str, seed: int) -> Path:
    return Path(cfg.work_dir) / "runs" / f"{model}-{target}-s{seed}-{run_hash(cfg, model)}"


def net_run_dir(cfg: DictConfig, model: str, seed: int) -> Path:
    """M2 的一次运行 =（模型，种子），所有目标在同一目录"""
    return run_dir(cfg, model, "watch" if model in WATCH_MODELS else "multi", seed)


def save_predictions(path: Path, split: str, pred: pl.DataFrame) -> None:
    write_parquet(pred, path / f"pred_{split}.parquet")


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
