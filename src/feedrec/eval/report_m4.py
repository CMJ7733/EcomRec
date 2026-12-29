"""M4 报告：序列长度曲线、全库分桶召回、ANN 与结论。只读预测文件，不导入 torch、lightgbm、faiss"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.figure import Figure
from omegaconf import DictConfig

from feedrec.data.audit_m4 import bucket_labels
from feedrec.eval.bootstrap import CI, bootstrap_diff, bootstrap_gauc, seed_diffs
from feedrec.eval.m4_runs import (
    RECALL_BASELINES,
    RECALL_MODELS,
    TWO_TOWERS,
    recall_run_dir,
    recall_seeds,
    seq_run_dir,
    seq_variants,
)
from feedrec.eval.recall_metrics import (
    coverage,
    hit_table,
    ndcg_table,
    recall_ceiling,
    recall_table,
)
from feedrec.eval.report import TEST_SPLITS, check_runs, fmt_ci, fmt_diff, fmt_num
from feedrec.eval.report_m2 import SeedTables, auc_table, table
from feedrec.eval.report_m3 import EFFECTIVE, verdict
from feedrec.eval.results import load_predictions, load_result
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.sequence import load_pointers, seq_build_id
from feedrec.features.store import feature_dir, load_manifest
from feedrec.recall.data import Corpus, cold_random_recall
from feedrec.utils.io import atomic_write

_STRATA = ("低活跃", "中活跃", "高活跃")
_PAIRS = (("tt", "itemcf"), ("tt", "pop"), ("tt_text", "tt"), ("tt_hard", "tt"))


# ---- 判定规则：看测试结果之前已定好，见 docs/superpowers/plans/2026-12-28-m4-sequence-recall.md ----


def span_conclusion(steps: list[tuple[int, str]]) -> str:
    """steps 按长度递增，每项为（该段终点长度，相对前一长度的判定）"""
    good = [v == EFFECTIVE for _, v in steps]
    n = good.index(False) if False in good else len(good)
    if any(good[n:]):
        return "收益不随长度单调，只列各段差值"
    if n == len(good):
        return f"到 {steps[-1][0]} 条仍有收益，未见上限"
    return f"收益到 {steps[n - 1][0]} 条为止" if n else "未见序列收益"


def _paired(a: SeedTables, b: SeedTables, n_boot: int) -> dict:
    """配对差值 a - b。没有随机性的一方只有一次运行，与对方的每个种子配对"""
    n = max(len(a), len(b))
    a, b = (t * n if len(t) == 1 else t for t in (a, b))
    diff, seeds = bootstrap_diff(a, b, n_boot), seed_diffs(a, b)
    return {"diff": diff, "seed_diffs": seeds, "verdict": verdict(diff, seeds)}


# ---- 序列 ----


def _curve(names: list[str], tables: dict[str, SeedTables], n_boot: int) -> list[dict]:
    """每个长度的 GAUC，以及相对前一长度的差值"""
    empty = {"diff": None, "seed_diffs": None, "verdict": None}
    return [{"model": m, "gauc": bootstrap_gauc(tables[m], n_boot),
             **(_paired(tables[m], tables[names[i - 1]], n_boot) if i else empty)} for i, m in enumerate(names)]


def _activity_strata(cfg: DictConfig, users: np.ndarray) -> list[np.ndarray]:
    """按训练期曝光数把测试段用户三等分。训练期天数相同，等价于按日均曝光"""
    counts = pl.read_parquet(feature_dir(cfg) / "train.parquet", columns=["user_id"]).group_by("user_id").len("n")
    order = pl.DataFrame({"user_id": users}).join(counts, on="user_id", how="left").with_columns(
        pl.col("n").fill_null(0)).sort("n", "user_id")["user_id"].to_numpy()
    return [np.sort(part) for part in np.array_split(order, 3)]


def _collect_sequence(cfg: DictConfig) -> tuple[dict, str, dict[str, str]]:
    variants = seq_variants(cfg)
    runs = {(v.name, s): seq_run_dir(cfg, v, s) for v in variants for s in cfg.seeds}
    shas = {split: check_runs(runs, split) for split in TEST_SPLITS}
    if len({sha for sha, _ in shas.values()}) > 1:
        raise ValueError(f"两个测试切分来自不同的代码提交：{ {k: v[0] for k, v in shas.items()} }")
    days, realtime = [v for v in variants if not v.realtime], variants[-1]
    names, n_boot, out = [v.name for v in days], cfg.n_boot, {}
    for split in TEST_SPLITS:
        tables = {v.name: [auc_table(load_predictions(runs[v.name, s], split), "y", "score") for s in cfg.seeds] for v in variants}
        ptr = load_pointers(cfg, split)
        length = (ptr["seq_end"] - ptr["seq_start"]).to_numpy()
        rows = _curve(names, tables, n_boot)
        for r, v in zip(rows, days):
            r["reach"] = float((length >= v.span).mean())
            r["params"] = load_result(runs[v.name, cfg.seeds[0]])["metrics"][split]["params_total"]
        if split == "test_random":  # 样本太少，只列数字
            rows = [r | {"verdict": None} for r in rows]
        out[split] = {"rows": rows, "n": ptr.height}
        if split == "test_biased":
            users = load_predictions(runs[names[0], cfg.seeds[0]], split)["user_id"].unique().sort().to_numpy()
            strata = [{"name": name, "n_users": len(part), "users": part.tolist(), "rows": _curve(
                names, {m: [t.filter(pl.col("user_id").is_in(part)) for t in ts] for m, ts in tables.items()}, n_boot)}
                for name, part in zip(_STRATA, _activity_strata(cfg, users))]
            rt = _paired(tables[realtime.name], tables[names[1]], n_boot) | {"gauc": bootstrap_gauc(tables[realtime.name], n_boot)}
    placebo = {m: bootstrap_gauc([auc_table(pl.read_parquet(runs[m, s] / "placebo.parquet"), "y", "score") for s in cfg.seeds], n_boot)
               for m in (names[1], realtime.name)}
    check = placebo[realtime.name]
    rt |= {"model": realtime.name, "base": names[1], "placebo": placebo, "biased": not check.lo <= 0.5 <= check.hi}
    steps = [(v.span, r["verdict"]) for v, r in zip(days[1:], out["test_biased"]["rows"][1:])]
    epochs = {v.name: [_best_epoch(runs[v.name, s]) for s in cfg.seeds] for v in variants}
    return ({"splits": out, "strata": strata, "realtime": rt, "spans": [v.span for v in days],
             "conclusion": span_conclusion(steps), "best_epochs": epochs}, *shas["test_biased"])


def _best_epoch(run: Path) -> int:
    return int(np.argmax(json.loads((run / "history.json").read_text(encoding="utf-8"))["valid_score"])) + 1


# ---- 召回 ----


def _collect_recall(cfg: DictConfig) -> tuple[dict, str, dict[str, str]]:
    runs = {(m, s): recall_run_dir(cfg, m, s) for m in RECALL_MODELS for s in recall_seeds(cfg, m)}
    shas = check_runs(runs, "test")
    corpus = Corpus.build(cfg, FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False), "test")
    truth, ks, k = corpus.truth, sorted(cfg.recall.ks), max(cfg.recall.ks)
    recs = {m: [load_predictions(runs[m, s], "test") for s in recall_seeds(cfg, m)] for m in RECALL_MODELS}
    hits = {m: [hit_table(r, truth) for r in rs] for m, rs in recs.items()}
    main = {m: [recall_table(h, k) for h in hs] for m, hs in hits.items()}
    rows = [{"model": m, **{f"recall_{x}": bootstrap_gauc([recall_table(h, x) for h in hits[m]], cfg.n_boot) for x in ks},
             "ndcg": bootstrap_gauc([ndcg_table(h, ks[0]) for h in hits[m]], cfg.n_boot),
             "coverage": float(np.mean([coverage(r, corpus.library.height, k) for r in recs[m]]))} for m in RECALL_MODELS]

    def bucket(key: str, value: int, label: str) -> dict | None:
        part = {m: [recall_table(h.filter(pl.col(key) == value), k) for h in hs] for m, hs in hits.items()}
        n = truth.filter(pl.col(key) == value).height
        return None if n == 0 else {
            "label": label, "share": n / truth.height, "queries": part["pop"][0].height,
            "recall": {m: float(np.mean([t["auc"].mean() for t in ts])) for m, ts in part.items()},
            "ablation": {m: _paired(part[m], part["tt"], cfg.n_boot) for m in ("tt_text", "tt_hard")}}

    buckets = {}
    for key, edges in (("heat", cfg.recall.heat_edges), ("fresh", cfg.recall.fresh_edges)):
        labels = [*enumerate(bucket_labels(list(edges))), (-1, "未知")]
        buckets[key] = [b for i, label in labels if (b := bucket(key, i, label))]
    return ({"rows": rows, "pairs": [{"a": a, "b": b, **_paired(main[a], main[b], cfg.n_boot)} for a, b in _PAIRS],
             "buckets": buckets, "ks": ks, "n_queries": corpus.queries.height, "n_truth": truth.height,
             "n_items": corpus.library.height, "ceiling": {str(x): recall_ceiling(truth, x) for x in ks},
             "cold_random": {str(x): cold_random_recall(corpus, x) for x in ks},
             "best_epochs": {m: [_best_epoch(runs[m, s]) for s in cfg.seeds] for m in TWO_TOWERS}}, *shas)


def _load_ann(cfg: DictConfig) -> dict:
    f = Path(cfg.work_dir) / "ann" / "ann.json"
    ann = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    source = recall_run_dir(cfg, "tt", cfg.seeds[0]).name
    if ann.get("source") != source:
        raise ValueError(f"没有与当前双塔 {source} 对应的索引对比：请先运行 14_ann.py")
    return ann


def collect_m4(cfg: DictConfig) -> dict:
    sequence, seq_sha, seq_train = _collect_sequence(cfg)
    recall, rec_sha, rec_train = _collect_recall(cfg)
    params = json.loads((recall_run_dir(cfg, "itemcf", 0) / "params.json").read_text(encoding="utf-8"))
    decays = sorted(cfg.recall.itemcf_decays)
    return {"sequence": sequence, "recall": recall, "ann": _load_ann(cfg), "meta": {
        "seeds": list(cfg.seeds), "n_boot": cfg.n_boot, "features": load_manifest(cfg)["build_id"], "seq": seq_build_id(cfg),
        "test_sha": {"序列": seq_sha, "召回": rec_sha}, "train_sha": seq_train | rec_train,
        "itemcf": params, "itemcf_on_edge": params["decay"] in (decays[0], decays[-1]) and params["decay"] < 1,  # 1 表示不衰减，没有更大的取值
        "best_epochs": sequence.pop("best_epochs") | recall.pop("best_epochs"),
        "max_epochs": {"seq": cfg.net.epochs, "tt": cfg.recall.two_tower.epochs}}}


# ---- 渲染 ----


def _agree(row: dict) -> str:
    s = row["seed_diffs"]
    return "—" if s is None else f"{max(sum(d > 0 for d in s), sum(d < 0 for d in s))}/{len(s)}"


def _diff(row: dict) -> str:
    return "—" if row["diff"] is None else fmt_diff(row["diff"], row["seed_diffs"])


def _render_curve(rows: list[dict]) -> list[str]:
    return table(["组", "GAUC（95% CI）", "相对前一长度", "同向种子", "判定"], (
        [r["model"], fmt_ci(r["gauc"]), _diff(r), _agree(r), r["verdict"] or "—"] for r in rows))


def _render_sequence(seq: dict) -> list[str]:
    lines = ["## 1. 序列长度曲线（长播）", "", "![序列长度与 GAUC](m4_spans.png)", ""]
    for split, name in TEST_SPLITS.items():
        data = seq["splits"][split]
        lines += [f"### {name}：`{split}`，{data['n']:,} 条", ""]
        if split == "test_random":
            lines += ["1K 的随机流量太少，只列数字，不下结论。", ""]
        lines += _render_curve(data["rows"])
        lines += ["历史达到该长度的样本占比：" + "；".join(f"{r['model']} {r['reach']:.1%}" for r in data["rows"][1:]) + "。", ""]
    lines += [f"各组网络相同，参数量都是 {seq['splits']['test_biased']['rows'][0]['params']:,}。", "",
              "### 按活跃度分层（普通流量）", "", "按训练期日均曝光把用户三等分。分层结果是次要结果。", ""]
    for s in seq["strata"]:
        lines += [f"**{s['name']}，{s['n_users']:,} 个用户**", "", *_render_curve(s["rows"])]
    rt = seq["realtime"]
    status = "**含统计偏差，不作结论**" if rt["biased"] else rt["verdict"]
    return lines + [
        "## 2. 实时序列（含当天行为）", "",
        *table(["组", "GAUC（95% CI）", f"相对 {rt['base']}", "同向种子", "判定"],
               [[rt["model"], fmt_ci(rt["gauc"]), _diff(rt), _agree(rt), status]]),
        "打乱检验（验证集，把反馈与标签在每个用户每天内一起打乱，GAUC 应为 0.5）："
        + "；".join(f"{m} {fmt_ci(ci)}" for m, ci in rt["placebo"].items()) + "。", ""]


def _render_recall(rec: dict) -> list[str]:
    lo, hi = rec["ks"][0], rec["ks"][-1]
    head = ["组", *(f"Recall@{k}" for k in rec["ks"]), f"NDCG@{lo}", f"覆盖率@{hi}"]
    body = [[r["model"], *(fmt_ci(r[f"recall_{k}"]) for k in rec["ks"]), fmt_ci(r["ndcg"]), f"{r['coverage']:.4f}"] for r in rec["rows"]]
    body += [["参照：上限", *(fmt_num(rec["ceiling"][str(k)]) for k in rec["ks"]), "—", "—"],
             ["参照：零曝光随机", *(fmt_num(rec["cold_random"][str(k)]) for k in rec["ks"]), "—", "—"]]
    lines = ["## 3. 全库召回", "",
             f"{rec['n_queries']:,} 次查询（用户×天），{rec['n_truth']:,} 条真实长播，视频库 {rec['n_items']:,} 个，精确检索，不做采样评估。", "",
             *table(head, body),
             "一天的真实长播可能多于 K 个，因此 Recall 有上限。「零曝光随机」为从可用但从未曝光的视频中随机推荐的期望值："
             "视频库只收录这批用户当月看过的视频，偏向新视频的模型会因此占便宜。", "",
             *table(["比较", f"Recall@{hi} 差值", "同向种子", "判定"], (
                 [f"{p['a']} - {p['b']}", _diff(p), _agree(p), p["verdict"]] for p in rec["pairs"]))]
    for key, title in (("heat", "按热度（查询日之前的曝光次数）"), ("fresh", "按上传天数")):
        lines += [f"### {title}：Recall@{hi}", "", *table(["桶", "真实长播占比", "查询数", *RECALL_MODELS], (
            [b["label"], f"{b['share']:.1%}", f"{b['queries']:,}", *(fmt_num(b["recall"][m]) for m in RECALL_MODELS)]
            for b in rec["buckets"][key]))]
    return lines + [f"### 消融：各热度桶的 Recall@{hi} 差值", "", *table(["桶", "tt_text - tt", "tt_hard - tt"], (
        [b["label"], *(_diff(b["ablation"][m]) for m in ("tt_text", "tt_hard"))] for b in rec["buckets"]["heat"]))]


def _render_ann(ann: dict) -> list[str]:
    return ["## 4. Faiss：精确检索与 HNSW", "",
            *table(["索引", "构建（秒）", "大小（MB）", f"与精确检索的 Top-{ann['k']} 重合度", "P50（毫秒）", "P99（毫秒）"], (
                [r["index"], f"{r['build_s']:.1f}", f"{r['size_mb']:.0f}", f"{r['overlap']:.4f}", f"{r['p50_ms']:.2f}", f"{r['p99_ms']:.2f}"]
                for r in ann["rows"])),
            f"{ann['n_items']:,} 个 {ann['dim']} 维向量，重合度按 {ann['n_queries']:,} 次查询计算；M={ann['m']}，efConstruction={ann['ef_construction']}。"
            f"耗时为单线程逐条查询 {ann['n_latency']:,} 次的实测，构建用 {ann['build_threads']} 线程。硬件：{ann['cpu']}，{ann['cores']} 核；"
            f"faiss {ann['faiss']}；提交 `{ann['git_sha']}`。不含「已看过」过滤，不代表线上延迟。", ""]


def render_m4(report: dict) -> str:
    seq, rec, meta = report["sequence"], report["recall"], report["meta"]
    pair = {(p["a"], p["b"]): p for p in rec["pairs"]}
    k, rt = rec["ks"][-1], seq["realtime"]
    late = [m for m, e in meta["best_epochs"].items() if meta["max_epochs"]["tt" if m in TWO_TOWERS else "seq"] in e]
    lines = ["## 结论", "", f"- **序列主结论**（普通流量长播 GAUC）：**{seq['conclusion']}**",
             f"- **召回主结论**（Recall@{k}，`tt - itemcf`）：**{pair['tt', 'itemcf']['verdict']}**",
             *(f"- 次要结果（Recall@{k}，`{a} - {b}`）：{pair[a, b]['verdict']}" for a, b in _PAIRS[1:]),
             f"- 次要结果（实时序列，`{rt['model']} - {rt['base']}`）："
             + ("打乱检验未通过，见第 2 节" if rt["biased"] else rt["verdict"]), ""]
    lines += _render_sequence(seq) + _render_recall(rec) + _render_ann(report["ann"])
    lines += ["## 5. 选参与训练", "",
              f"ItemCF 的衰减系数在验证集上选为 {meta['itemcf']['decay']:g}（"
              + "；".join(f"{s['decay']:g} 为 {s['recall']:.4f}" for s in meta["itemcf"]["scores"]) + "）。"
              + ("选中的值在网格边缘，更优的值可能在网格之外。" if meta["itemcf_on_edge"] else ""), "",
              "各种子的最优轮：" + "；".join(f"{m} {', '.join(map(str, e))}" for m, e in meta["best_epochs"].items()) + "。", ""]
    if late:
        lines += [f"{'、'.join(late)} 有种子的最优轮就是允许的最后一轮，可能未训练充分。", ""]
    train = "；".join(f"{m} `{s}`" for m, s in meta["train_sha"].items())
    return "\n".join(lines + [
        "## 说明", "",
        "- 只有区间不含 0 且全部种子严格同向，才写「有效」或「更差」。未做多重比较校正。",
        "- 区间按用户 bootstrap，只反映用户抽样；训练随机性看同向种子数。",
        f"- {'、'.join(f'`{m}`' for m in RECALL_BASELINES)} 没有随机性，只跑一次，与双塔的每个种子分别配对。",
        "- KuaiRand-1K 只有 1,000 个用户，区间较宽，也不说明对新用户的泛化能力。",
        "- 召回率是在「这批用户当月看过的视频」里算的。没有曝光过的好视频算作未命中，因此是下界，且偏向与线上策略相似的模型。",
        "- 查询日还不可用的真实长播保留在分母中，算作未召回。",
        "- 历史只含普通流量，默认截止到前一天；训练期前几天的历史达不到最长的跨度。",
        "- 实时组只含已播完的行为，但日志没有记录点击的时刻：双列同屏曝光、之后才点开的视频仍可能提前可见，实时收益是上限。",
        "- 检索只用一级类目，不代表语义检索的上限。", "",
        f"种子：{', '.join(map(str, meta['seeds']))}；按用户 bootstrap {meta['n_boot']} 次；主特征 `{meta['features']}`，序列 `{meta['seq']}`。",
        "测试提交：" + "；".join(f"{m} `{s}`" for m, s in meta["test_sha"].items()) + f"。训练提交：{train}。"]) + "\n"


# ---- 长度曲线图 ----

_INK, _MUTED, _GRID, _LINE, _SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#2a78d6", "#fcfcfb"


def plot_spans(report: dict, path: Path) -> None:
    """全部用户与三个活跃度分层各一格，共用纵轴。图中只用英文：Colab 默认没有中文字体"""
    seq = report["sequence"]
    panels = [("All users", seq["splits"]["test_biased"]["rows"]),
              *zip(("Low activity", "Medium activity", "High activity"), (s["rows"] for s in seq["strata"]))]
    fig = Figure(figsize=(12, 3.9), facecolor=_SURFACE, layout="constrained")
    for i, (ax, (title, rows)) in enumerate(zip(fig.subplots(1, len(panels), sharey=True), panels)):
        cis: list[CI] = [r["gauc"] for r in rows]
        x, mean = np.arange(len(rows)), np.array([c.mean for c in cis])
        ax.vlines(x, [c.lo for c in cis], [c.hi for c in cis], color=_LINE, lw=2, alpha=0.35)
        ax.plot(x, mean, color=_LINE, lw=2, marker="o", ms=8, mec=_SURFACE, mew=2)
        for at in {0, int(np.argmax(mean))}:  # 只标起点与最高点
            ax.annotate(f"{mean[at]:.4f}", (at, cis[at].hi), xytext=(0, 5), textcoords="offset points", ha="center",
                        color=_INK, fontsize=9)
        ax.set_facecolor(_SURFACE)
        ax.set_title(title, color=_INK, fontsize=11, loc="left")
        ax.set_xticks(x, [str(n) for n in seq["spans"]])
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.margins(y=0.18)
        ax.grid(axis="y", color=_GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=_MUTED, length=0, labelsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
        if i == 0:
            ax.set_ylabel("Long-view GAUC", color=_MUTED, fontsize=9.5)
    fig.supxlabel("History span (events, up to the previous day). Bars: 95% CI by user bootstrap. Y axis does not start at 0.",
                  fontsize=9, color=_MUTED)
    atomic_write(path, lambda p: fig.savefig(p, dpi=160, format="png"))
