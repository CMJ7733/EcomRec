"""M3 报告：名次对比、纠偏四组、概率质量、回放与结论。只读预测文件，不导入 torch"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.figure import Figure
from omegaconf import DictConfig

from feedrec.data.split import assign_split
from feedrec.eval.bootstrap import (
    CI,
    bootstrap_diff,
    bootstrap_ratio_diff,
    same_sign,
    seed_diffs,
    topk_rate,
    topk_seed_rates,
)
from feedrec.eval.calibration import pcoc
from feedrec.eval.debias_runs import (
    PRE,
    PRIMARY,
    TESTED_GROUPS,
    VALID_SPLIT,
    debias_run_dir,
    replay_file,
    select_variants,
    training_commits,
    valid_score,
    variants,
)
from feedrec.eval.rank_metrics import gauc
from feedrec.eval.replay import randomness_check
from feedrec.eval.report import (
    TARGET_NAMES,
    TEST_SPLITS,
    check_runs,
    fmt_ci,
    fmt_diff,
    fmt_num,
    mean_metric,
)
from feedrec.eval.report_m2 import SeedTables, auc_table, compare, table
from feedrec.eval.results import MTL_MODELS, load_predictions, load_result, net_run_dir, run_dir
from feedrec.features.debias import (
    clip_weights,
    debias_build_id,
    density_info,
    effective_ratio,
    load_weights,
)
from feedrec.features.store import load_manifest
from feedrec.utils.io import atomic_write, read_parquet

M1_MODELS = ("popularity", "lgb", "deepfm")
FT_GROUPS = ("ft_rand", "ft_std")
EFFECTIVE, WORSE, UNSTABLE, NULL = "有效", "更差", "不稳定，不下结论", "无显著差异"
RETRAINING, UNDEFINED = "收益来自再训练，不来自随机流量", "无法计算"


# ---- 判定规则：看测试结果之前已定好，见 docs/superpowers/plans/2026-12-28-m3-debias.md ----


def verdict(ci: CI, seeds: list[float]) -> str:
    """单个差值：区间不含 0 且全部种子严格同号，才下结论"""
    if math.isnan(ci.mean):
        return UNDEFINED
    if ci.lo <= 0 <= ci.hi:
        return NULL
    if not same_sign(seeds) or (seeds[0] > 0) != (ci.lo > 0):
        return UNSTABLE
    return EFFECTIVE if ci.lo > 0 else WORSE


def main_verdict(vs_none: tuple[CI, list[float]], vs_control: tuple[CI, list[float]]) -> str:
    """先看是否胜过不纠偏；胜过之后才用普通流量微调检验收益是否只来自再训练"""
    first = verdict(*vs_none)
    if first != EFFECTIVE:
        return f"相对不纠偏{NULL}" if first == NULL else first
    second = verdict(*vs_control)
    return second if second in (EFFECTIVE, UNSTABLE, UNDEFINED) else RETRAINING


# ---- 汇总 ----


def _check_milestone(name: str, runs: dict[tuple, Path], valid_split: str = "valid") -> tuple[str, dict[str, str]]:
    """同一里程碑的全部测试必须来自同一提交；不同里程碑可以不同"""
    checked = [check_runs(runs, split, valid_split) for split in TEST_SPLITS]
    if len(shas := {sha for sha, _ in checked}) > 1:
        raise ValueError(f"{name} 的两个测试切分来自不同的代码提交：{sorted(shas)}")
    return checked[0]


def _name(group: str, param: str) -> str:
    return group if param == "-" else f"{group} {param}"


def _mean(values: list[float | None]) -> float:
    return float("nan") if None in values else float(np.mean(values))


class _Collector:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg, self.n_boot, self.seeds = cfg, cfg.n_boot, list(cfg.debias.seeds)
        self.targets, self.selected = list(cfg.debias.targets), select_variants(cfg)

    def dirs(self, group: str) -> list[Path]:
        return [debias_run_dir(self.cfg, self.selected[group], s) for s in self.seeds]

    def ranks(self, split: str) -> dict[str, list[dict]]:
        """M1 与 M2 的模型按 GAUC 排名。并列不可传递，因此名次不合并，只标出与上一名的差值是否稳定"""
        cfg, out = self.cfg, {}
        targets = [t for t in ("is_click", PRIMARY) if t in cfg.targets]
        tables: dict[str, dict[str, SeedTables]] = {t: {} for t in targets}
        for m in M1_MODELS:
            for t in targets:
                tables[t][m] = [auc_table(load_predictions(run_dir(cfg, m, t, s), split), "y", "score") for s in cfg.seeds]
        for m in MTL_MODELS:
            for s in cfg.seeds:
                pred = load_predictions(net_run_dir(cfg, m, s), split)
                for t in targets:
                    tables[t].setdefault(m, []).append(auc_table(pred, t, f"p_{t}"))
        for t, by_model in tables.items():
            rows = []
            for m in sorted(by_model, key=lambda m: -np.mean([gauc(x) for x in by_model[m]])):
                above = rows[-1]["model"] if rows else m
                c = compare({above: by_model[above], m: by_model[m]}, above, self.n_boot)[m]
                tied = bool(rows) and verdict(c["diff"], c["seed_diffs"]) in (NULL, UNSTABLE)
                rows.append({"model": m, "rank": len(rows) + 1, **c, "tied": tied})
            out[t] = rows
        return out

    def split(self, split: str) -> dict:
        tables: dict[str, dict[str, SeedTables]] = {t: {} for t in self.targets}
        ratios: dict[tuple[str, str], list[float]] = {}
        for g in TESTED_GROUPS:
            for d in self.dirs(g):
                pred = load_predictions(d, split)
                for t in self.targets:
                    rows = pred.filter(pl.col(t).is_not_null())
                    tables[t].setdefault(g, []).append(auc_table(rows, t, f"p_{t}"))
                    ratios.setdefault((g, t), []).append(pcoc(rows[t].to_numpy(), rows[f"p_{t}"].to_numpy()))
        groups, control = {}, {}
        for t in self.targets:
            groups[t] = [{"group": g, **c, "logloss": mean_metric([load_result(d) for d in self.dirs(g)], split, f"{t}/logloss"),
                          "pcoc": float(np.mean(ratios[g, t]))}
                         for g, c in compare(tables[t], "none", self.n_boot).items()]
            a, b = tables[t]["ft_rand"], tables[t]["ft_std"]
            control[t] = {"diff": bootstrap_diff(a, b, self.n_boot), "seed_diffs": seed_diffs(a, b)}
        return {"ranks": self.ranks(split), "groups": groups, "control": control, "reference": self.reference(split, tables)}

    def common_seeds(self) -> list[int]:
        return [s for s in self.seeds if s in self.cfg.seeds]

    def reference(self, split: str, tables: dict[str, dict[str, SeedTables]]) -> dict[str, dict]:
        """M2 原单塔与同种子的 none：训练数据相同，只差早停用哪种流量"""
        if not (common := self.common_seeds()):
            return {}
        preds, out = [load_predictions(net_run_dir(self.cfg, "single", s), split) for s in common], {}
        for t in self.targets:
            old = [auc_table(p.filter(pl.col(t).is_not_null()), t, f"p_{t}") for p in preds]
            new = [tables[t]["none"][self.seeds.index(s)] for s in common]
            out[t] = compare({"none": new, "single": old}, "none", self.n_boot)["single"]
        return out

    def replay(self) -> dict:
        files = {g: [replay_file(self.cfg, d) for d in self.dirs(g)] for g in TESTED_GROUPS}
        if missing := [f.parent.name for fs in files.values() for f in fs if not f.exists()]:
            raise FileNotFoundError(f"这些运行没有回放结果：{missing}")
        tables = {g: [pl.read_parquet(f) for f in fs] for g, fs in files.items()}

        def diff(a: str, b: str, k: int) -> dict:
            seeds = np.subtract(topk_seed_rates(tables[a], k), topk_seed_rates(tables[b], k)).tolist()
            return {"diff": bootstrap_ratio_diff(tables[a], tables[b], k, self.n_boot), "seed_diffs": seeds}

        by_k = {}
        for k in self.cfg.debias.replay.ks:
            rows = [{"group": g, "rate": topk_rate(ts, k, self.n_boot),
                     "hits": float(np.mean([(t["rank"] <= k).sum() for t in ts])),
                     **(diff(g, "none", k) if g != "none" else {"diff": None, "seed_diffs": None})}
                    for g, ts in tables.items()]
            by_k[str(k)] = {"rows": rows, "control": diff("ft_rand", "ft_std", k)}
        shown = tables["none"][0]
        return {"by_k": by_k, "overall": float(shown["long_view"].mean()), "n": shown.height}

    # ---- 训练信息 ----

    def vs_pre(self) -> dict[str, dict[str, float]]:
        """选中的微调与同种子底座在随机验证段上的 GAUC 差值，按种子平均"""
        def score(d: Path, t: str) -> float | None:
            return load_result(d)["metrics"][VALID_SPLIT][f"{t}/gauc"]

        base = [debias_run_dir(self.cfg, PRE, s) for s in self.seeds]
        return {g: {t: _mean([score(d, t) for d in self.dirs(g)]) - _mean([score(d, t) for d in base])
                    for t in self.targets} for g in FT_GROUPS}

    def best_epochs(self) -> dict[str, list[int]]:
        """各组选中参数的长播网络在每个种子上的最优轮，从 1 开始"""
        return {g: [int(np.argmax(json.loads((d / "history.json").read_text(encoding="utf-8"))[PRIMARY]["valid_score"])) + 1
                    for d in self.dirs(g)] for g in TESTED_GROUPS}


def collect_m3(cfg: DictConfig) -> dict:
    ranked = [t for t in ("is_click", PRIMARY) if t in cfg.targets]
    c = _Collector(cfg)
    milestones = {
        "M1": _check_milestone("M1", {(m, t, s): run_dir(cfg, m, t, s) for m in M1_MODELS for t in ranked for s in cfg.seeds}),
        "M2": _check_milestone("M2", {(m, s): net_run_dir(cfg, m, s) for m in MTL_MODELS for s in cfg.seeds}),
        "M3": _check_milestone("M3", {(g, s): d for g in TESTED_GROUPS for s, d in zip(c.seeds, c.dirs(g))}, VALID_SPLIT),
    }
    replay = c.replay()
    splits = {split: c.split(split) for split in TEST_SPLITS}
    primary = splits["test_random"]
    diffs = {r["group"]: (r["diff"], r["seed_diffs"]) for r in primary["groups"][PRIMARY]}
    control = primary["control"][PRIMARY]
    log = read_parquet(Path(cfg.work_dir) / "interim" / "log.parquet").select("video_id", "date", "is_rand", "duration_ms")
    density, raw = density_info(cfg), load_weights(cfg).drop_nulls().to_numpy()
    n_ft = min(density["n_std"], density["n_rand"])
    return {
        "conclusion": {"main": main_verdict(diffs["ft_rand"], (control["diff"], control["seed_diffs"])),
                       "weight": verdict(*diffs["weight"])},
        "splits": splits, "replay": replay, "randomness": randomness_check(assign_split(log, cfg)),
        "meta": {
            "selected": {g: v.param for g, v in c.selected.items()},
            "valid_scores": {_name(v.group, v.param): valid_score(cfg, v) for v in variants(cfg)},
            "vs_pre": c.vs_pre(), "best_epochs": c.best_epochs(), "finetune_epochs": cfg.debias.finetune.epochs,
            "n_finetune": n_ft, "random_share": n_ft / density["n_rand"], "density_auc": density["auc"],
            "effective_ratio": {"不截断" if cap is None else f"{cap:g}": effective_ratio(clip_weights(raw, cap))
                                for cap in cfg.debias.weight_caps},
            "seeds": c.seeds, "base_seeds": list(cfg.seeds), "reference_seeds": c.common_seeds(), "n_boot": cfg.n_boot,
            "features": load_manifest(cfg)["build_id"], "debias": debias_build_id(cfg),
            "test_sha": {k: sha for k, (sha, _) in milestones.items()}, "train_sha": training_commits(cfg, c.selected),
        },
    }


# ---- 渲染 ----


def _agree(row: dict) -> str:
    """与多数方向相同的种子数"""
    s = row["seed_diffs"]
    return "—" if s is None else f"{max(sum(d > 0 for d in s), sum(d < 0 for d in s))}/{len(s)}"


def _diff(row: dict) -> str:
    return fmt_diff(row["diff"], row["seed_diffs"])


def _by_split(report: dict, title: str, section) -> list[str]:
    lines = [f"## {title}", ""]
    for split, name in TEST_SPLITS.items():
        lines += [f"### {name}：`{split}`", "", *section(report["splits"][split])]
    return lines


def _render_ranks(data: dict) -> list[str]:
    lines = []
    for t, rows in data["ranks"].items():
        lines += [f"**{TARGET_NAMES[t]}**", "", *table(["名次", "模型", "GAUC（95% CI）", "与上一名的差值", "同向种子", ""], (
            [str(r["rank"]), r["model"], fmt_ci(r["gauc"]), "—" if r["diff"] is None else _diff(r), _agree(r),
             "与上一名并列" if r["tied"] else ""] for r in rows))]
    return lines


def _render_groups(data: dict) -> list[str]:
    lines = []
    for t, rows in data["groups"].items():
        body = [[r["group"], fmt_ci(r["gauc"]), "基线" if r["diff"] is None else _diff(r), _agree(r)] for r in rows]
        c = data["control"][t]
        body.append(["ft_rand - ft_std", "—", _diff(c), _agree(c)])
        if t in data["reference"]:
            ref = data["reference"][t]
            body.append(["参照：M2 单塔", fmt_ci(ref["gauc"]), _diff(ref), _agree(ref)])
        lines += [f"**{TARGET_NAMES[t]}**", "", *table(["组", "GAUC（95% CI）", "相对 none 的差值", "同向种子"], body)]
    return lines


def _render_replay(report: dict) -> list[str]:
    r, rand = report["replay"], report["randomness"]
    lines = ["## 4. 随机流量回放（长播）", ""]
    for k, data in r["by_k"].items():
        body = [[x["group"], fmt_ci(x["rate"]), f"{x['hits']:,.0f}", "基线" if x["diff"] is None else _diff(x), _agree(x)]
                for x in data["rows"]]
        body.append(["ft_rand - ft_std", "—", "—", _diff(data["control"]), _agree(data["control"])])
        lines += [f"**Top-{k}**", "", *table(["组", "长播率（95% CI）", "平均命中数", "相对 none 的差值", "同向种子"], body)]
    lines += [
        f"参照：全部 {r['n']:,} 条随机曝光的长播率为 {r['overall']:.4f}。命中很少的 Top-K 只作参考，主报 Top-100。", "",
        f"随机性检查：{rand['n_videos']:,} 个候选，其中 {rand['n_unexposed']:,} 个没有随机曝光；曝光次数的方差均值比 {rand['dispersion']:.2f}"
        f"（均匀时约为 1），与历史热度的 Spearman 相关 {rand['spearman']:.3f}。"
        + ("" if rand["uniform"] else "**曝光并不均匀，回放只作参考。**"), ""]
    return lines


def _render_conclusion(report: dict) -> list[str]:
    main, meta = report["conclusion"]["main"], report["meta"]
    lines = ["## 结论", "", f"- **主结论**（随机流量长播，`ft_rand`）：**{main}**",
             f"- 次要结果（随机流量长播，`weight - none`）：{report['conclusion']['weight']}"]
    if main != EFFECTIVE and meta["random_share"] < 1:
        lines.append(f"- 受对照组样本量限制，微调只用了 {meta['n_finetune']:,} 条随机样本，占 3 天随机流量的 {meta['random_share']:.0%}，"
                     "不能外推为「全部随机流量也无效」。")
    return [*lines, ""]


def _render_training(meta: dict) -> list[str]:
    limit = meta["finetune_epochs"]
    late = [g for g in FT_GROUPS if limit in meta["best_epochs"][g]]
    lines = ["## 5. 选参与训练", "",
             *table(["组与参数", "随机验证段长播 GAUC", ""], (
                 [name, fmt_num(s), "选中" if name in {_name(g, p) for g, p in meta["selected"].items()} else ""]
                 for name, s in meta["valid_scores"].items())),
             *table(["微调 − `pre`（随机验证段 GAUC）", *(TARGET_NAMES[t] for t in meta["vs_pre"]["ft_rand"])], (
                 [g, *("—" if math.isnan(v) else f"{v:+.4f}" for v in d.values())] for g, d in meta["vs_pre"].items())),
             "长播网络各种子的最优轮：" + "；".join(f"{g} {', '.join(map(str, e))}" for g, e in meta["best_epochs"].items()) + "。", ""]
    if late:
        lines += [f"{'、'.join(late)} 有种子的最优轮就是允许的最后一轮（{limit}），可能未训练充分。", ""]
    ratios = "；".join(f"{k} 为 {v:.1%}" for k, v in meta["effective_ratio"].items())
    return [*lines, f"密度比分类器折外 AUC {meta['density_auc']:.4f}；各截断阈值的有效样本比例：{ratios}。"
            f"两组微调各用 {meta['n_finetune']:,} 条，占 3 天随机流量的 {meta['random_share']:.0%}。", ""]


def render_m3(report: dict) -> str:
    meta = report["meta"]
    lines = _render_conclusion(report)
    lines += _by_split(report, "1. 名次对比（M1 与 M2 的模型）", _render_ranks)
    lines += ["![两种流量上的名次](m3_ranks.png)", ""]
    lines += _by_split(report, "2. 纠偏各组", _render_groups)
    lines += ["## 3. 随机流量上的概率质量", ""]
    for t, rows in report["splits"]["test_random"]["groups"].items():
        lines += [f"**{TARGET_NAMES[t]}**", "", *table(["组", "LogLoss", "PCOC"], (
            [r["group"], fmt_num(r["logloss"]), fmt_num(r["pcoc"])] for r in rows))]
    lines += _render_replay(report) + _render_training(meta)
    shas = "；".join(f"{m} `{s}`" for m, s in meta["test_sha"].items())
    train = "；".join(f"{_name(g, meta['selected'].get(g, '-'))} `{s}`" for g, s in meta["train_sha"].items())
    return "\n".join(lines + [
        "## 说明", "",
        "- 只有区间不含 0 且全部种子严格同向，才写「有效」或「更差」。先判 `ft_rand - none`，胜过之后才用 `ft_rand - ft_std` 检验收益是否只来自再训练。",
        "- 主结论只看随机流量的长播 GAUC，其余都是次要结果。未做多重比较校正。",
        "- 区间按用户 bootstrap，只反映用户抽样；训练随机性看同向种子数。",
        "- 每组参数按随机验证段的长播 GAUC 选出；点击与秒滑沿用同一参数，未必是各自最优。",
        f"- 参照行的 M2 单塔用普通验证段早停，只与同种子（{', '.join(map(str, meta['reference_seeds']))}）的 `none` 比较。",
        "- 名次按均值排列。并列不可传递：相邻都并列时，首尾仍可能有稳定差异。",
        "- PCOC 为平均预测除以平均标签，大于 1 为高估。",
        "- 随机流量测试段在 M1、M2 已评估过，本实验的动机就来自那些结果；M3 的模型只在它上面测了一次。",
        "- 密度比只能修正日志中可见的用户与视频差异，并假定曝光策略在 4/11–4/24 之间没有大变化。",
        "- 回放固定用测试段第一天的特征，之后几天会逐渐过时。结论只适用于这些候选视频和单列 `tab=1`。", "",
        f"纠偏种子：{', '.join(map(str, meta['seeds']))}；名次对比种子：{', '.join(map(str, meta['base_seeds']))}；"
        f"按用户 bootstrap {meta['n_boot']} 次；主特征 `{meta['features']}`，随机流量特征 `{meta['debias']}`。",
        f"测试提交：{shas}。M3 训练提交：{train}。"]) + "\n"


# ---- 名次对比图 ----

_LABELS = {"popularity": "Popularity", "lgb": "LightGBM", "deepfm": "DeepFM", "single": "Single-task",
           "mmoe": "MMoE", "mmoe_tab": "MMoE + tab gate", "ple": "PLE"}
_TITLES = {"is_click": "Click", "long_view": "Long view"}
_INK, _MUTED, _ACCENT, _SURFACE = "#0b0b0b", "#898781", "#2a78d6", "#fcfcfb"


def plot_ranks(report: dict, path: Path) -> None:
    """连线图，纵轴为名次。图中只用英文：Colab 默认没有中文字体"""
    ranks = {split: report["splits"][split]["ranks"] for split in TEST_SPLITS}
    targets = list(ranks["test_biased"])
    fig = Figure(figsize=(6.4 * len(targets), 4.6), facecolor=_SURFACE, layout="constrained")
    for ax, t in zip(np.atleast_1d(fig.subplots(1, len(targets))), targets):
        left, right = ({r["model"]: r for r in ranks[s][t]} for s in TEST_SPLITS)
        for m, a in left.items():
            b = right[m]
            color = _MUTED if a["rank"] == b["rank"] else _ACCENT
            ax.plot([0, 1], [a["rank"], b["rank"]], color=color, lw=2, marker="o", ms=8, mec=_SURFACE, mew=2, clip_on=False)
            for x, r, align in ((-0.05, a, "right"), (1.05, b, "left")):
                text = (f"{_LABELS[m]}  {r['gauc'].mean:.4f}  #{r['rank']}" if align == "right"
                        else f"#{r['rank']}  {r['gauc'].mean:.4f}  {_LABELS[m]}")
                ax.text(x, r["rank"], text, ha=align, va="center", color=_INK, fontsize=9.5)
        for x, name in ((0, "Standard traffic"), (1, "Random traffic")):
            ax.text(x, 0.35, name, ha="center", va="bottom", color=_INK, fontsize=10, weight="bold")
        ax.set(xlim=(-1.0, 2.0), ylim=(len(left) + 0.4, 0))
        ax.set_title(f"{_TITLES[t]}: rank by GAUC", color=_INK, fontsize=12, loc="left")
        ax.axis("off")
    fig.supxlabel("Blue: rank changes between traffic types. Adjacent models may be tied; see the report tables.",
                  fontsize=9, color=_MUTED)
    atomic_write(path, lambda p: fig.savefig(p, dpi=160, format="png"))
