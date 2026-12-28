"""M2 消融报告：多目标、tab 门控、时长、校准、融合。只读预测文件，不加载模型，不导入 torch"""
from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import polars as pl
from omegaconf import DictConfig

from feedrec.eval.bootstrap import (
    bootstrap_composite_diff,
    bootstrap_diff,
    bootstrap_gauc,
    seed_diffs,
)
from feedrec.eval.calibration import TabCalibrator, ece, pcoc
from feedrec.eval.fusion import (
    COMPOSITE,
    ROUTES,
    composite,
    fuse,
    route_probs,
    route_tables,
    search_weights,
    single_route,
)
from feedrec.eval.rank_metrics import compute_logloss, gauc, user_day_auc, valid_user_ratio
from feedrec.eval.report import (
    TARGET_NAMES,
    TEST_SPLITS,
    check_runs,
    fmt_ci,
    fmt_diff,
    fmt_num,
    mean_metric,
    require_done,
)
from feedrec.eval.results import (
    MTL_MODELS,
    WATCH_MODELS,
    load_predictions,
    load_result,
    net_run_dir,
    run_dir,
    run_hash,
)
from feedrec.eval.watch_metrics import top1_duration, user_day_xauc
from feedrec.features.store import feature_dir, load_manifest

_METHODS = {"不校准": None, "Platt": "platt", "Isotonic": "isotonic"}
_FUSION_LABELS = {"is_click": "点击", "long_view": "长播", "is_like": "点赞", "not_skip": "未秒滑"}

SeedTables = list[pl.DataFrame]  # 每个种子一张 user_day_auc 表


def _auc_table(df: pl.DataFrame, y: str, score: str) -> pl.DataFrame:
    return user_day_auc(*(df[c].to_numpy() for c in (y, score, "user_id", "date")))


def _compare(tables: dict[str, SeedTables], baseline: str, n_boot: int) -> dict[str, dict]:
    """每个模型的 GAUC 与相对基线的配对差值"""
    return {m: {"gauc": bootstrap_gauc(t, n_boot),
                "diff": None if m == baseline else bootstrap_diff(t, tables[baseline], n_boot),
                "seed_diffs": None if m == baseline else seed_diffs(t, tables[baseline])}
            for m, t in tables.items()}


class _Collector:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg, self.seeds, self.n_boot = cfg, list(cfg.seeds), cfg.n_boot

    def preds(self, model: str, split: str) -> Iterable[pl.DataFrame]:
        for s in self.seeds:
            yield load_predictions(net_run_dir(self.cfg, model, s), split)

    def results(self, model: str) -> list[dict]:
        return [load_result(net_run_dir(self.cfg, model, s)) for s in self.seeds]

    # ---- 多目标、tab 门控、与 M1 对比 ----

    def multitask(self, split: str) -> tuple[dict, dict, dict]:
        targets = list(self.cfg.net.targets)
        tables: dict[str, dict[str, SeedTables]] = {t: {m: [] for m in MTL_MODELS} for t in targets}
        for m in MTL_MODELS:
            for pred in self.preds(m, split):
                for t in targets:
                    tables[t][m].append(_auc_table(pred.filter(pl.col(t).is_not_null()), t, f"p_{t}"))

        def rows(t: str, models: tuple[str, ...]) -> list[dict]:
            compared = _compare({m: tables[t][m] for m in models}, models[0], self.n_boot)
            return [{"model": m, **c, **{k: mean_metric(self.results(m), split, f"{t}/{k}")
                                         for k in ("gauc_group", "auc", "logloss", "valid_user_ratio")}}
                    for m, c in compared.items()]

        vs_m1 = {}
        for t in self.cfg.targets:
            m1 = [_auc_table(load_predictions(run_dir(self.cfg, "deepfm", t, s), split), "y", "score") for s in self.seeds]
            compared = _compare({"deepfm": m1, **tables[t]}, "deepfm", self.n_boot)
            vs_m1[t] = [{"model": m, **c} for m, c in compared.items()]
        return ({t: rows(t, ("single", "mmoe", "ple")) for t in targets},
                {t: rows(t, ("mmoe", "mmoe_tab")) for t in targets}, vs_m1)

    # ---- 时长 ----

    def duration_edges(self) -> list[float]:
        """训练期单列样本时长的四分位点（毫秒）"""
        train = pl.read_parquet(feature_dir(self.cfg) / "train.parquet", columns=["tab", "duration_ms"])
        single = train.filter(pl.col("tab").is_in(list(self.cfg.single_column_tabs)))["duration_ms"].to_numpy()
        return np.quantile(single, [0.25, 0.5, 0.75]).tolist()

    def watch(self, split: str, edges: list[float]) -> tuple[list[dict], dict]:
        variants = [("wt_log", "wt_log", "score"), ("wt_wlr", "wt_wlr", "score"),
                    ("d2q", "wt_d2q", "score"), ("d2q_quantile", "wt_d2q", "quantile")]
        xauc, lv, top, avg, strata = {}, {}, {}, 0.0, {}
        coverage: list[float] = []
        for name, model, col in variants:
            xauc[name], lv[name], tops, layered = [], [], [], []
            for pred in self.preds(model, split):
                u, d, dur, s = (pred[c].to_numpy() for c in ("user_id", "date", "duration_ms", col))
                xauc[name].append(user_day_xauc(pred["play_ms"].to_numpy(), s, u, d))
                lv[name].append(_auc_table(pred, "long_view", col))
                t, avg = top1_duration(s, dur, u, d)  # 组内平均时长与模型无关
                tops.append(t)
                parts = [pred.filter(pl.Series(np.searchsorted(edges, dur, side="right") == b))
                         for b in range(len(edges) + 1)]
                layered.append([gauc(_auc_table(p, "long_view", col)) for p in parts])
                coverage = [valid_user_ratio(*(p[c].to_numpy() for c in ("long_view", "user_id", "date")))
                            if p.height else float("nan") for p in parts]
            top[name], strata[name] = float(np.mean(tops)), np.mean(layered, axis=0).tolist()

        # 参照：不用模型的排序、真实播放时长的排序、验证集中位数
        play = pred["play_ms"].to_numpy()
        xauc["duration_only"] = [user_day_xauc(play, dur, u, d)] * len(self.seeds)
        lv["duration_only"] = [_auc_table(pred, "long_view", "duration_ms")] * len(self.seeds)
        top["duration_only"] = top1_duration(dur, dur, u, d)[0]
        constant = next(iter(self.preds("wt_log", "valid")))["play_ms"].median()

        x = _compare(xauc, "wt_log", self.n_boot)
        v = _compare(lv, "wt_log", self.n_boot)
        mae = {name: mean_metric(self.results(model), split, "mae") for name, model, _ in variants}
        mae |= {"d2q_quantile": float("nan"), "duration_only": float("nan")}  # 不是播放秒数的预测
        rows = [{"model": m, "xauc": x[m]["gauc"], "xauc_diff": x[m]["diff"], "xauc_seed_diffs": x[m]["seed_diffs"],
                 "mae": mae[m], "long_view": v[m]["gauc"], "long_view_diff": v[m]["diff"],
                 "long_view_seed_diffs": v[m]["seed_diffs"], "top1_duration": top[m] / 1000}
                for m in x]
        return rows, {
            "avg_duration": avg / 1000, "strata": strata, "coverage": coverage,
            "true_top1_duration": top1_duration(play, dur, u, d)[0] / 1000,
            "constant": constant / 1000, "constant_mae": float(np.abs(play - constant).mean()) / 1000}

    # ---- 校准与融合 ----

    def fit_calibrators(self, model: str, method: str) -> list[dict[str, TabCalibrator]]:
        """每个种子一组，只在验证集上拟合"""
        out = []
        for pred in self.preds(model, "valid"):
            fitted = {}
            for t in ROUTES:
                rows = pred.filter(pl.col(t).is_not_null())
                fitted[t] = TabCalibrator(method, self.cfg.calib.min_count).fit(
                    *(rows[c].to_numpy() for c in (f"p_{t}", t, "tab")))
            out.append(fitted)
        return out

    def calibration(self, model: str, split: str, fitted: dict[str, list[dict[str, TabCalibrator]]]) -> dict:
        n_bins = self.cfg.calib.n_bins
        values: dict[tuple[str, str], list[list[float]]] = {}
        for i, pred in enumerate(self.preds(model, split)):
            for t in ROUTES:
                rows = pred.filter(pl.col(t).is_not_null())
                raw, y, tab, u, d = (rows[c].to_numpy() for c in (f"p_{t}", t, "tab", "user_id", "date"))
                for name, method in _METHODS.items():
                    p = fitted[method][i][t].predict(raw, tab) if method else raw
                    values.setdefault((t, name), []).append(
                        [ece(y, p, n_bins), pcoc(y, p), compute_logloss(y, p), gauc(user_day_auc(y, p, u, d))])

        def spread(v: list[float]) -> tuple[float, float, float]:
            return float(np.mean(v)), float(np.min(v)), float(np.max(v))

        return {t: [{"method": name, **dict(zip(("ece", "pcoc", "logloss", "gauc"), map(spread, zip(*values[t, name]))))}
                    for name in _METHODS] for t in ROUTES}

    def calibrated(self, model: str, split: str, fitted: list[dict[str, TabCalibrator]]) -> list[pl.DataFrame]:
        """各目标概率换成校准后的值，含该目标无定义的行"""
        return [pred.with_columns(
            pl.Series(f"p_{t}", c[t].predict(pred[f"p_{t}"].to_numpy(), pred["tab"].to_numpy())) for t in ROUTES)
            for pred, c in zip(self.preds(model, split), fitted)]

    def fusion(self, preds: list[pl.DataFrame], weights: tuple[float, ...], best: str) -> dict:
        candidates = {r: single_route(r) for r in ROUTES} | {"fusion": weights}
        probs = [route_probs(p) for p in preds]
        tables: dict[str, dict[str, SeedTables]] = {}
        for name, w in candidates.items():
            per_seed = [route_tables(fuse(q, w), p) for q, p in zip(probs, preds)]
            tables[name] = {t: [x[t] for x in per_seed] for t in _FUSION_LABELS}
        rows = []
        for name, by_label in tables.items():
            g = {t: float(np.mean([gauc(x) for x in ts])) for t, ts in by_label.items()}
            rows.append({"route": name, **g, "composite": composite(g)})
        a, b = tables["fusion"], tables[best]
        diff = {"composite": bootstrap_composite_diff({t: a[t] for t in COMPOSITE}, {t: b[t] for t in COMPOSITE}, self.n_boot)}
        diff |= {t: bootstrap_diff(a[t], b[t], self.n_boot) for t in _FUSION_LABELS}
        seeds = {t: seed_diffs(a[t], b[t]) for t in _FUSION_LABELS}
        seeds["composite"] = np.mean([seeds[t] for t in COMPOSITE], axis=0).tolist()
        return {"rows": rows, "diff": diff, "seed_diffs": seeds}


def select_model(cfg: DictConfig) -> tuple[str, dict[str, float]]:
    """验证集 select 指标种子平均最高的多目标模型，以及各模型的分数"""
    c = _Collector(cfg)
    scores = {m: mean_metric(c.results(m), "valid", "select") for m in MTL_MODELS}
    if undefined := [m for m, s in scores.items() if np.isnan(s)]:
        raise ValueError(f"这些模型没有验证集选模指标：{undefined}")
    return max(scores, key=scores.get), scores


def collect_m2(cfg: DictConfig) -> dict:
    models = (*MTL_MODELS, *WATCH_MODELS)
    runs = {(m, s): net_run_dir(cfg, m, s) for m in models for s in cfg.seeds}
    require_done(runs, "valid")
    checked = {split: check_runs(runs, split) for split in TEST_SPLITS}
    shas = {sha for sha, _ in checked.values()}
    if len(shas) > 1:
        raise ValueError(f"两个测试切分来自不同的代码提交：{sorted(shas)}")
    train_shas = checked["test_biased"][1]
    m1_runs = {("deepfm", t, s): run_dir(cfg, "deepfm", t, s) for t in cfg.targets for s in cfg.seeds}
    m1_sha, m1_train = [check_runs(m1_runs, split) for split in TEST_SPLITS][0]

    c = _Collector(cfg)
    selected, scores = select_model(cfg)
    fitted = {m: c.fit_calibrators(selected, m) for m in ("platt", "isotonic")}
    weights, best = search_weights(c.calibrated(selected, "valid", fitted["platt"]), list(cfg.fusion.grid))
    edges = c.duration_edges()

    splits = {}
    for split in TEST_SPLITS:
        multitask, tab_gate, vs_m1 = c.multitask(split)
        watch, layers = c.watch(split, edges)
        splits[split] = {
            "multitask": multitask, "tab_gate": tab_gate, "vs_m1": vs_m1, "watch": watch, "watch_layers": layers,
            "calibration": c.calibration(selected, split, fitted),
            "fusion": c.fusion(c.calibrated(selected, split, fitted["platt"]), weights, best),
        }
    return {
        "meta": {
            "selected": selected, "select_scores": scores, "weights": list(weights), "best_route": best,
            "calib_tabs": {t: fitted["platt"][0][t].tabs for t in ROUTES},
            "duration_edges": [e / 1000 for e in edges], "seeds": list(cfg.seeds), "n_boot": cfg.n_boot,
            "features": load_manifest(cfg)["build_id"], "git_sha": shas.pop(),
            "runs": {m: {"hash": run_hash(cfg, m), "train_sha": train_shas[m]} for m in models},
            "m1": {"hash": run_hash(cfg, "deepfm"), "train_sha": m1_train["deepfm"], "git_sha": m1_sha},
            "params": {m: {k: c.results(m)[0]["metrics"]["valid"][k]
                           for k in ("n_nets", "params_non_embedding", "params_total")} for m in MTL_MODELS},
        },
        "splits": splits,
    }


# ---- 渲染 ----


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(r) + " |" for r in lines] + [""]


def _spread(v: tuple[float, float, float]) -> str:
    return "—" if np.isnan(v[0]) else f"{v[0]:.4f} ({v[1]:.4f}–{v[2]:.4f})"


def _both_splits(report: dict, title: str, section: Callable[[dict], list[str]]) -> list[str]:
    lines = [f"## {title}", ""]
    for split, name in TEST_SPLITS.items():
        lines += [f"### {name}：`{split}`", "", *section(report["splits"][split])]
    return lines


def _render_targets(key: str, full: bool) -> Callable[[dict], list[str]]:
    extra = {"gauc_group": "组等权 GAUC", "auc": "AUC", "logloss": "LogLoss", "valid_user_ratio": "有效用户占比"} if full else {}

    def section(data: dict) -> list[str]:
        lines = []
        for target, rows in data[key].items():
            lines += [f"**{TARGET_NAMES[target]}**", ""]
            lines += _table(["模型", "GAUC（95% CI）", *extra.values(), "相对基线 GAUC（95% CI）"], (
                [r["model"], fmt_ci(r["gauc"]), *(fmt_num(r[k]) for k in extra), fmt_diff(r["diff"], r["seed_diffs"])] for r in rows))
        return lines
    return section


def _render_watch(meta: dict) -> Callable[[dict], list[str]]:
    e = [f"{x:.1f}" for x in meta["duration_edges"]]
    layers = [f"< {e[0]} 秒", f"{e[0]}–{e[1]} 秒", f"{e[1]}–{e[2]} 秒", f"≥ {e[2]} 秒"]

    def section(data: dict) -> list[str]:
        extra = data["watch_layers"]
        return [
            *_table(["模型", "XAUC（95% CI）", "相对基线 XAUC", "MAE（秒）", "长播 GAUC（95% CI）", "相对基线长播 GAUC", "首位视频时长（秒）"], (
                [r["model"], fmt_ci(r["xauc"]), fmt_diff(r["xauc_diff"], r["xauc_seed_diffs"]), fmt_num(r["mae"]), fmt_ci(r["long_view"]),
                 fmt_diff(r["long_view_diff"], r["long_view_seed_diffs"]), f"{r['top1_duration']:.2f}"] for r in data["watch"])),
            f"参照：组内平均时长 {extra['avg_duration']:.2f} 秒；按真实播放时长排序，首位视频平均 {extra['true_top1_duration']:.2f} 秒，"
            "模型高于后者才说明偏向长视频。"
            f"固定预测 {extra['constant']:.2f} 秒（验证集播放中位数）的 MAE 为 {extra['constant_mae']:.4f} 秒。", "",
            "按视频时长分层的长播 GAUC：", "",
            *_table(["模型", *layers], [
                *([m, *map(fmt_num, v)] for m, v in extra["strata"].items()),
                ["有效用户占比", *map(fmt_num, extra["coverage"])]]),
        ]
    return section


def _render_calibration(data: dict) -> list[str]:
    lines = []
    for target, rows in data["calibration"].items():
        lines += [f"**{TARGET_NAMES[target]}**", ""]
        lines += _table(["方法", "ECE", "PCOC", "LogLoss", "GAUC"], (
            [r["method"], *(_spread(r[k]) for k in ("ece", "pcoc", "logloss", "gauc"))] for r in rows))
    return lines


def _render_fusion(best: str) -> Callable[[dict], list[str]]:
    names = {**{r: f"单路：{TARGET_NAMES[r]}" for r in ROUTES}, "is_skip": "单路：1 - 秒滑", "fusion": "融合"}

    def section(data: dict) -> list[str]:
        f, keys = data["fusion"], [*_FUSION_LABELS, "composite"]
        rows = [[names[r["route"]] + ("（最佳单路）" if r["route"] == best else ""), *(fmt_num(r[k]) for k in keys)]
                for r in f["rows"]]
        rows.append(["融合 - 最佳单路（95% CI）", *(fmt_diff(f["diff"][k], f["seed_diffs"][k]) for k in keys)])
        return _table(["分数", *(f"{v} GAUC" for v in _FUSION_LABELS.values()), "三项平均"], rows)
    return section


def render_m2(report: dict) -> str:
    meta = report["meta"]
    lines = ["## 模型规模", ""]
    lines += _table(["模型", "网络数", "每个网络的非嵌入参数", "总参数"], (
        [m, str(p["n_nets"]), f"{p['params_non_embedding'] // p['n_nets']:,}", f"{p['params_total']:,}"]
        for m, p in meta["params"].items()))
    lines += _both_splits(report, "1. 多目标（基线 single）", _render_targets("multitask", full=True))
    lines += _both_splits(report, "2. tab 门控（基线 mmoe）", _render_targets("tab_gate", full=False))
    lines += _both_splits(report, "3. 时长（基线 wt_log，只含单列 tab）", _render_watch(meta))
    lines += _both_splits(report, f"4. 校准（{meta['selected']}）", _render_calibration)
    lines += _both_splits(report, f"5. 融合（{meta['selected']}，Platt 校准后）", _render_fusion(meta["best_route"]))
    lines += _both_splits(report, "6. 与 M1 DeepFM 对比（基线 deepfm）", _render_targets("vs_m1", full=False))

    scores = "；".join(f"{m} {fmt_num(s)}" for m, s in meta["select_scores"].items())
    weights = "，".join(f"{TARGET_NAMES[r]} {w:g}" for r, w in zip(ROUTES, meta["weights"]))
    tabs = "；".join(f"{TARGET_NAMES[t]} {v}" for t, v in meta["calib_tabs"].items())
    runs = "；".join(f"{m} `{r['hash']}`@`{r['train_sha']}`" for m, r in meta["runs"].items())
    lines += [
        "## 说明", "",
        "- GAUC 与 XAUC 按（用户，天）分组、按曝光加权。校准表为种子平均（最小–最大）。三项平均指点击、长播、未秒滑。",
        "- 区间只反映用户抽样，不含训练随机性。标「种子方向不一致」的差值，各种子有正有负（或为 0），不下结论。",
        "- 选模、校准和融合权重只用普通流量的验证集。随机流量的正样本率不同，校准在那里不保证有效。",
        "- 多目标模型按点击、长播、秒滑的平均 GAUC 早停；单塔的点赞网络按自己的 GAUC 早停。",
        "- 可计算点赞 GAUC 的用户很少，点赞结果只作参考。",
        "- WLR 的几率高估时长，不报告 MAE；`d2q_quantile` 是同时长视频中的分位，不是秒数。",
        "- `duration_only` 只按视频时长从长到短排序，不使用模型。",
        "- DeepFM 的结构与每个目标单独早停的方式都和 M2 不同，第 6 节不是单一因素的对比。", "",
        f"选中模型：{meta['selected']}（验证集三项平均：{scores}）。融合权重：{weights}。单独校准的 tab：{tabs}。", "",
        f"种子：{', '.join(map(str, meta['seeds']))}；按用户 bootstrap {meta['n_boot']} 次；特征 `{meta['features']}`；"
        f"测试提交 `{meta['git_sha']}`。运行标识与训练提交：{runs}。"
        f"M1 DeepFM `{meta['m1']['hash']}`@`{meta['m1']['train_sha']}`，测试提交 `{meta['m1']['git_sha']}`",
    ]
    return "\n".join(lines) + "\n"
