"""由测试集预测生成报告。只接受测试切分，避免把验证集成绩当作最终成绩"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from feedrec.eval.bootstrap import CI, bootstrap_diff, bootstrap_gauc, same_sign
from feedrec.eval.rank_metrics import user_day_auc
from feedrec.eval.results import is_done, load_predictions, load_result, run_dir, run_hash
from feedrec.features.store import load_manifest

TEST_SPLITS = {"test_biased": "普通流量（有偏）", "test_random": "随机流量（无偏）"}
TARGET_NAMES = {"is_click": "点击", "long_view": "长播", "is_like": "点赞", "is_skip": "秒滑"}


def mean_metric(results: list[dict], split: str, key: str) -> float:
    values = [r["metrics"][split][key] for r in results]
    return float("nan") if None in values else float(np.mean(values))


def require_done(runs: dict[tuple, Path], split: str) -> None:
    missing = [d.name for d in runs.values() if not is_done(d, split)]
    if missing:
        raise FileNotFoundError(f"{split} 缺少这些运行：{missing}")


def check_runs(runs: dict[tuple, Path], split: str, valid_split: str = "valid") -> tuple[str, dict[str, str]]:
    """运行齐全、测试来自同一提交、每个模型的训练来自同一提交，否则报错。

    键的第一项为模型名，valid_split 为训练时写出的验证切分。返回（测试提交，{模型: 训练提交}）。
    """
    require_done(runs, split)
    results = {k: load_result(d) for k, d in runs.items()}
    shas = {r["metrics"][split]["git_sha"] for r in results.values()}
    if len(shas) > 1:
        raise ValueError(f"结果来自不同的代码提交，不能放在同一张表：{sorted(shas)}")

    train_shas = {}
    for m in dict.fromkeys(k[0] for k in runs):
        shas_m = {r["metrics"].get(valid_split, {}).get("git_sha") for (name, *_), r in results.items() if name == m}
        if len(shas_m) > 1:
            raise ValueError(f"{m} 的各次训练来自不同提交：{sorted(map(str, shas_m))}，请删除旧运行后重训")
        train_shas[m] = shas_m.pop()
    return shas.pop(), train_shas


def collect_report(cfg: DictConfig, split: str, models: list[str], baseline: str) -> dict:
    if split not in TEST_SPLITS:
        raise ValueError(f"报告只接受测试切分 {list(TEST_SPLITS)}，收到 {split}")
    runs = {(m, t, s): run_dir(cfg, m, t, s) for m in models for t in cfg.targets for s in cfg.seeds}
    test_sha, train_shas = check_runs(runs, split)
    results = {k: load_result(d) for k, d in runs.items()}

    tables = {}
    for target in cfg.targets:
        per_seed = {}
        for m in models:
            preds = [load_predictions(runs[m, target, s], split) for s in cfg.seeds]
            per_seed[m] = [user_day_auc(*(p[c].to_numpy() for c in ("y", "score", "user_id", "date"))) for p in preds]
        rows = []
        for m in models:
            res = [results[m, target, s] for s in cfg.seeds]
            rows.append({
                "model": m, "gauc": bootstrap_gauc(per_seed[m], cfg.n_boot),
                "diff": None if m == baseline else bootstrap_diff(per_seed[m], per_seed[baseline], cfg.n_boot),
                **{k: mean_metric(res, split, k) for k in ("gauc_group", "auc", "logloss", "valid_user_ratio")},
            })
        tables[target] = rows
    return {
        "split": split, "baseline": baseline, "seeds": list(cfg.seeds), "n_boot": cfg.n_boot,
        "features": load_manifest(cfg)["build_id"], "git_sha": test_sha,
        "runs": {m: {"hash": run_hash(cfg, m), "train_sha": train_shas[m]} for m in models},
        "tables": tables,
    }


def fmt_num(v: float) -> str:
    return "—" if math.isnan(v) else f"{v:.4f}"


def fmt_ci(ci: CI) -> str:
    return "—" if math.isnan(ci.mean) else f"{ci.mean:.4f} [{ci.lo:.4f}, {ci.hi:.4f}]"


def fmt_diff(ci: CI | None, seeds: list[float] | None = None) -> str:
    """seeds 为逐种子差值；区间不含 0 但种子不同号时注明"""
    if ci is None:
        return "基线"
    if math.isnan(ci.mean):
        return "—"
    text = f"{ci.mean:+.4f} [{ci.lo:+.4f}, {ci.hi:+.4f}]"
    if ci.lo <= 0 <= ci.hi:
        return text + "（无显著差异）"
    return text if seeds is None or same_sign(seeds) else text + "（种子方向不一致）"


def render(report: dict) -> str:
    split = report["split"]
    lines = [f"## {TEST_SPLITS[split]}：`{split}`", ""]
    for target, rows in report["tables"].items():
        lines += [f"### {TARGET_NAMES[target]}", "",
                  "| 模型 | GAUC（95% CI） | 组等权 GAUC | AUC | LogLoss | 有效用户占比 | 相对基线 GAUC（95% CI） |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            nums = " | ".join(fmt_num(r[k]) for k in ("gauc_group", "auc", "logloss", "valid_user_ratio"))
            lines.append(f"| {r['model']} | {fmt_ci(r['gauc'])} | {nums} | {fmt_diff(r['diff'])} |")
        lines.append("")
    runs = "；".join(f"{m} `{r['hash']}`@`{r['train_sha']}`" for m, r in report["runs"].items())
    lines.append("GAUC 按（用户，天）分组、按曝光加权；有效用户指至少有一天同时含正负样本的用户。\n")
    lines.append(
        f"基线：{report['baseline']}；种子：{', '.join(map(str, report['seeds']))}；"
        f"按用户 bootstrap {report['n_boot']} 次；特征 `{report['features']}`；"
        f"测试提交 `{report['git_sha']}`。运行标识与训练提交：{runs}")
    return "\n".join(lines) + "\n"


def render_report(cfg: DictConfig, split: str, models: list[str], baseline: str) -> str:
    return render(collect_report(cfg, split, models, baseline))
