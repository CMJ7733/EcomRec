"""M4 报告：用随机生成的预测文件检查，不训练，不导入 torch"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import work_cfg

from feedrec.eval.bootstrap import CI
from feedrec.eval.m4_runs import TWO_TOWERS, recall_run_dir, seq_run_dir, seq_variants
from feedrec.eval.report_m4 import collect_m4, plot_spans, render_m4, span_conclusion
from feedrec.eval.results import evaluate, save_predictions, save_run
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.sequence import build_sequence_data
from feedrec.features.store import feature_dir
from feedrec.features.text import build_text_vectors, make_encoder
from feedrec.recall.baselines import run_baseline, write_recs
from feedrec.recall.data import Corpus, day_number
from feedrec.utils.io import write_json, write_parquet

NOISE = {"seq0": 3.0, "seq5": 1.5, "seq20": 1.5, "seq60": 0.8, "seq5_rt": 1.0}


@pytest.mark.parametrize("verdicts, want", [
    (["有效", "有效", "有效"], "到 1000 条仍有收益"),
    (["有效", "无显著差异", "更差"], "收益到 50 条为止"),
    (["有效", "有效", "不稳定，不下结论"], "收益到 200 条为止"),
    (["无显著差异", "无显著差异", "更差"], "未见序列收益"),
    (["无显著差异", "有效", "无显著差异"], "不随长度单调"),
    (["有效", "更差", "有效"], "不随长度单调"),
])
def test_span_conclusion(verdicts, want):
    assert want in span_conclusion(list(zip([50, 200, 1000], verdicts)))


def _seq_runs(cfg):
    for i, v in enumerate(seq_variants(cfg)):
        for seed in cfg.seeds:
            path, rng = seq_run_dir(cfg, v, seed), np.random.default_rng([seed, i])
            for split in ("valid", "test_biased", "test_random"):
                df = pl.read_parquet(feature_dir(cfg) / f"{split}.parquet").select("user_id", "date", y="long_view")
                pred = df.with_columns(score=pl.Series(df["y"].to_numpy() + rng.normal(0, NOISE[v.name], df.height)))
                save_predictions(path, split, pred)
                save_run(cfg, path, {"model": v.name}, split, evaluate(pred) | {"params_total": 1234})
                if split == "valid" and v.span == 5:
                    write_parquet(pred.with_columns(score=pl.Series(rng.random(df.height))), path / "placebo.parquet")
            write_json({"valid_score": [0.5, 0.6, 0.55]}, path / "history.json")


def _recall_runs(cfg, pipe):
    for stage in ("valid", "test"):
        corpus = Corpus.build(cfg, pipe, stage)
        for m in ("pop", "itemcf"):
            run_baseline(cfg, corpus, m, stage)
        for i, m in enumerate(TWO_TOWERS):
            for seed in cfg.seeds:
                rng, out = np.random.default_rng([seed, i]), []
                for user, d in corpus.queries.iter_rows():
                    ok = np.setdiff1d(np.flatnonzero(corpus.avail_day <= day_number(d)), corpus.blocked(user, day_number(d)))
                    items = rng.choice(ok, min(20, ok.size), replace=False)
                    out.append(pl.DataFrame({"user_id": user, "date": d, "item": items, "rank": range(1, items.size + 1)}))
                write_recs(cfg, corpus, m, seed, stage, pl.concat(out))
                write_json({"valid_score": [0.1, 0.2]}, recall_run_dir(cfg, m, seed) / "history.json")


@pytest.fixture(scope="module")
def m4_work(feature_work, interim_dir, tmp_path_factory):
    work = tmp_path_factory.mktemp("m4") / "work"
    shutil.copytree(feature_work, work)
    shutil.copy(interim_dir / "captions.parquet", work / "interim")
    cfg = work_cfg(work)
    pipe = FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False)
    build_sequence_data(cfg)
    library = Corpus.build(cfg, pipe, "test").library
    build_text_vectors(cfg, library, np.arange(200), make_encoder(cfg))
    _seq_runs(cfg)
    _recall_runs(cfg, pipe)
    row = {"index": "Flat", "build_s": 1.0, "size_mb": 2.0, "overlap": 1.0, "p50_ms": 0.1, "p99_ms": 0.2}
    write_json({"rows": [row], "k": 20, "n_items": 300, "n_queries": 10, "dim": 16, "m": 32, "ef_construction": 100,
                "n_latency": 20, "build_threads": 2, "cpu": "测试 CPU", "cores": 2, "faiss": "1", "git_sha": "x",
                "source": recall_run_dir(cfg, "tt", cfg.seeds[0]).name}, work / "ann" / "ann.json")
    return work


@pytest.fixture(scope="module")
def report(m4_work):
    return collect_m4(work_cfg(m4_work))


@pytest.fixture
def m4(m4_work, tmp_path):
    """可修改的副本"""
    shutil.copytree(m4_work, tmp_path / "work")
    return work_cfg(tmp_path / "work")


def _edit(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_sequence_table(report):
    rows = report["sequence"]["splits"]["test_biased"]["rows"]
    assert [r["model"] for r in rows] == ["seq0", "seq5", "seq20", "seq60"]
    assert rows[0]["diff"] is None and rows[1]["verdict"] == "有效" and rows[3]["verdict"] == "有效"
    assert rows[1]["diff"].mean == pytest.approx(rows[1]["gauc"].mean - rows[0]["gauc"].mean)
    assert 0 <= rows[3]["reach"] <= 1 and rows[1]["reach"] == 1
    assert all(r["verdict"] is None for r in report["sequence"]["splits"]["test_random"]["rows"])  # 样本太少，不下结论


def test_activity_strata_cover_every_user_with_full_curves(report, m4_work):
    strata = report["sequence"]["strata"]
    cfg = work_cfg(m4_work)
    users = pl.read_parquet(feature_dir(cfg) / "test_biased.parquet")["user_id"].n_unique()
    assert len(strata) == 3 and sum(s["n_users"] for s in strata) == users
    for s in strata:
        assert [r["model"] for r in s["rows"]] == ["seq0", "seq5", "seq20", "seq60"]
        assert s["rows"][1]["diff"] is not None


def test_activity_strata_use_training_period_only(m4, report):
    """给 20 个用户加训练曝光，他们应全部进入高活跃层"""
    f = feature_dir(m4) / "train.parquet"
    df = pl.read_parquet(f)
    pl.concat([df, *[df.filter(pl.col("user_id") < 20)] * 3]).write_parquet(f)
    after = collect_m4(m4)["sequence"]["strata"]
    assert set(range(20)) <= set(after[2]["users"]) and not set(range(20)) <= set(report["sequence"]["strata"][2]["users"])


def test_unbiased_placebo_allows_a_realtime_conclusion(report):
    rt = report["sequence"]["realtime"]
    assert not rt["biased"] and rt["verdict"] == "有效"
    assert "不作结论" not in render_m4(report).split("## 3.")[0].split("实时")[-1]


def test_biased_placebo_blocks_the_realtime_conclusion(m4):
    for seed in m4.seeds:
        f = seq_run_dir(m4, seq_variants(m4)[-1], seed) / "placebo.parquet"
        df = pl.read_parquet(f)
        df.with_columns(score=pl.col("y") * 0.5 + pl.col("score")).write_parquet(f)
    r = collect_m4(m4)
    assert r["sequence"]["realtime"]["biased"] and "含统计偏差，不作结论" in render_m4(r)


def test_deterministic_baseline_pairs_with_every_seed(report, m4_work):
    n = len(work_cfg(m4_work).seeds)
    pairs = {(p["a"], p["b"]): p for p in report["recall"]["pairs"]}
    assert set(pairs) == {("tt", "itemcf"), ("tt", "pop"), ("tt_text", "tt"), ("tt_hard", "tt")}
    assert all(len(p["seed_diffs"]) == n for p in pairs.values())
    rows = {r["model"]: r for r in report["recall"]["rows"]}
    p = pairs["tt", "itemcf"]
    assert p["diff"].mean == pytest.approx(rows["tt"]["recall_20"].mean - rows["itemcf"]["recall_20"].mean)


def test_buckets(report):
    r = report["recall"]
    for key in ("heat", "fresh"):
        assert sum(b["share"] for b in r["buckets"][key]) == pytest.approx(1)
    cold = r["buckets"]["heat"][0]
    assert cold["label"] == "0" and cold["recall"]["pop"] == 0 and cold["recall"]["itemcf"] == 0
    assert 0 < r["ceiling"]["20"] <= 1 and r["cold_random"]["20"] >= 0


def test_main_recall_verdict_is_reported(report):
    md = render_m4(report)
    main = next(p for p in report["recall"]["pairs"] if (p["a"], p["b"]) == ("tt", "itemcf"))
    assert f"**{main['verdict']}**" in md and "Recall@20" in md


def test_sequence_and_recall_may_come_from_different_commits(m4):
    for v in seq_variants(m4):
        for s in m4.seeds:
            _edit(seq_run_dir(m4, v, s) / "result.json", lambda r: [m.update(git_sha="aaa0000") for m in r["metrics"].values()])
    r = collect_m4(m4)
    assert r["meta"]["test_sha"]["序列"] == "aaa0000" != r["meta"]["test_sha"]["召回"]


def test_mixed_commits_missing_runs_and_foreign_ann_are_rejected(m4):
    f = seq_run_dir(m4, seq_variants(m4)[1], m4.seeds[0]) / "result.json"
    keep = f.read_text(encoding="utf-8")
    _edit(f, lambda r: r["metrics"]["test_biased"].update(git_sha="other00"))
    with pytest.raises(ValueError, match="不同的代码提交"):
        collect_m4(m4)
    f.write_text(keep, encoding="utf-8")
    ann = Path(m4.work_dir) / "ann/ann.json"
    _edit(ann, lambda r: r.update(source="rc_tt-recall-s42-old"))
    with pytest.raises(ValueError, match="14_ann"):
        collect_m4(m4)
    (recall_run_dir(m4, "tt", m4.seeds[0]) / "pred_test.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        collect_m4(m4)


def test_boundary_choices_are_flagged(m4, report):
    for seed in m4.seeds:
        write_json({"valid_score": [0.1, 0.2, 0.3]}, seq_run_dir(m4, seq_variants(m4)[1], seed) / "history.json")
        _edit(recall_run_dir(m4, "itemcf", 0) / "params.json", lambda r: r.update(decay=0.7))
    r = collect_m4(m4)
    assert r["meta"]["itemcf_on_edge"] and "网格边缘" in render_m4(r)
    assert r["meta"]["best_epochs"]["seq5"] == [3, 3]


def test_report_has_no_nan_or_none(report, tmp_path):
    md = render_m4(report)
    assert "nan" not in md and "None" not in md
    for text in ("结论", "长度曲线", "活跃度", "实时", "按热度", "按上传天数", "消融", "HNSW", "1,000 个用户", "没有记录点击的时刻"):
        assert text in md, text
    json.dumps(report)
    plot_spans(report, tmp_path / "x.png")
    assert (tmp_path / "x.png").stat().st_size > 10_000


def test_missing_gauc_shows_a_dash(report):
    import copy
    r = copy.deepcopy(report)
    r["sequence"]["splits"]["test_random"]["rows"][1]["gauc"] = CI(*[float("nan")] * 3)
    assert "nan" not in render_m4(r)


def test_no_decay_is_a_natural_limit_not_a_grid_edge(m4):
    """衰减系数为 1 表示不衰减，不存在更大的取值"""
    _edit(recall_run_dir(m4, "itemcf", 0) / "params.json", lambda r: r.update(decay=1.0))
    assert not collect_m4(m4)["meta"]["itemcf_on_edge"]
