from __future__ import annotations

import json
import re
from datetime import date

import numpy as np
import polars as pl
import pytest
from conftest import work_cfg
from test_recall_data import _apr, _corpus

from feedrec.eval.m4_runs import recall_run_dir, recall_seeds
from feedrec.eval.results import load_predictions, load_result
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir
from feedrec.recall.baselines import itemcf, popular, run_baseline
from feedrec.recall.data import Corpus, check_recs

D = date(2022, 4, 30)


def _pipe(cfg):
    return FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False)


@pytest.fixture(scope="module")
def corpus(feature_work):
    cfg = work_cfg(feature_work)
    return Corpus.build(cfg, _pipe(cfg), "test")


def _items(recs, user):
    return recs.filter(pl.col("user_id") == user).sort("rank")["item"].to_list()


def test_popular_by_hand():
    """视频 5：2 个用户；视频 7：1 个用户看了两次；视频 6：1 个用户；视频 8：太早"""
    old = dict.fromkeys(range(1, 10), _apr(1))
    c = _corpus([(2, 5, _apr(28), 1, 0), (3, 5, _apr(29), 1, 0), (2, 7, _apr(28), 1, 0), (2, 7, _apr(29), 1, 0),
                 (2, 6, _apr(29), 1, 0), (4, 8, _apr(26), 1, 0), (5, 8, _apr(26), 1, 0), (1, 9, D, 1, 0),
                 (3, 9, D, 1, 0)], old)
    ids = c.library["video_id"].to_list()
    recs = popular(c, 10, days=3)
    assert [ids[i] for i in _items(recs, 1)] == [5, 7, 6]
    assert [ids[i] for i in _items(recs, 3)] == [7, 6]  # 用户 3 看过 5
    assert _items(popular(c, 1, days=3), 1) == _items(recs, 1)[:1]


def _brute_force(corpus, k, decay):
    """先算完整的物品余弦相似度，再逐用户打分"""
    n, rows = corpus.library.height, []
    users = sorted(corpus.positives["user_id"].unique())
    for user, d in corpus.queries.iter_rows():
        day = (d - date(1970, 1, 1)).days
        w = np.zeros((len(users), n))
        for u, t, item in corpus.positives.select("user_id", "day", "item").iter_rows():
            if t < day:
                w[users.index(u), item] = max(w[users.index(u), item], decay ** (day - t))
        norm = np.linalg.norm(w, axis=0)
        c = np.divide(w, norm, out=np.zeros_like(w), where=norm > 0)
        score = w[users.index(user)] @ (c.T @ c) if user in users else np.zeros(n)
        score[corpus.blocked(user, day)] = 0
        for r, i in enumerate(np.lexsort((np.arange(n), -np.round(score, 9)))[:k], 1):
            if score[i] > 1e-12:
                rows.append((user, d, int(i), r))
    return rows


def test_itemcf_matches_explicit_item_similarity():
    rng = np.random.default_rng(0)
    rows = [(int(rng.integers(8)), int(rng.integers(30)), _apr(int(rng.integers(20, 30))), int(rng.random() < .7), 0)
            for _ in range(120)] + [(u, 30 + u, D, 1, 0) for u in range(9)]
    c = _corpus(rows, dict.fromkeys(range(40), _apr(1)))
    for decay in (0.7, 1.0):
        assert itemcf(c, 10, decay).sort("user_id", "rank").rows() == _brute_force(c, 10, decay)


def test_decay_prefers_recent_co_watches():
    """用户 1 近期看 A、早先看 B；A 与 X、B 与 Y 分别被他人共同观看"""
    c = _corpus([(1, 1, _apr(29), 1, 0), (1, 2, _apr(12), 1, 0), (2, 1, _apr(20), 1, 0), (2, 3, _apr(20), 1, 0),
                 (3, 2, _apr(20), 1, 0), (3, 4, _apr(20), 1, 0), (1, 5, D, 1, 0)], dict.fromkeys(range(1, 6), _apr(1)))
    assert _items(itemcf(c, 5, 0.7), 1) == [2, 3]


def test_recs_pass_check_and_do_not_depend_on_the_future(corpus):
    d = date(2022, 5, 3)
    past = corpus.positives.filter(pl.col("day") < (d - date(1970, 1, 1)).days)
    import dataclasses
    truncated = dataclasses.replace(corpus, positives=past)
    for recall in (lambda c: popular(c, 20, 3), lambda c: itemcf(c, 20, 0.85)):
        recs = recall(corpus)
        check_recs(recs, corpus)
        assert recs["rank"].max() == 20
        assert recs.filter(pl.col("date") == d).equals(recall(truncated).filter(pl.col("date") == d))


def test_user_without_history_gets_no_itemcf_recs():
    c = _corpus([(1, 1, _apr(29), 1, 0), (2, 2, D, 1, 0)], dict.fromkeys((1, 2), _apr(1)))
    assert itemcf(c, 5, 1.0).height == 0
    empty = _corpus([(1, 1, D, 1, 0)], {1: _apr(1)})
    assert itemcf(empty, 5, 1.0).height == 0 and popular(empty, 5, 3).height == 0


def test_test_stage_uses_the_decay_chosen_on_valid(built):
    cfg = built
    run = lambda m, s, split: run_baseline(cfg, Corpus.build(cfg, _pipe(cfg), split), m, s)  # noqa: E731
    with pytest.raises(FileNotFoundError, match="stage=valid"):
        run("itemcf", "test", "test")
    for model in ("pop", "itemcf"):
        run(model, "valid", "valid")
    path = recall_run_dir(cfg, "itemcf", 0)
    params = json.loads((path / "params.json").read_text())
    assert params["decay"] == max(params["scores"], key=lambda s: s["recall"])["decay"]
    write = json.dumps(params | {"decay": 0.123})
    (path / "params.json").write_text(write)
    corpus = Corpus.build(cfg, _pipe(cfg), "test")
    run_baseline(cfg, corpus, "itemcf", "test")
    assert load_predictions(path, "test").equals(itemcf(corpus, max(cfg.recall.ks), 0.123))
    metrics = load_result(path)["metrics"]
    assert all(re.fullmatch(r"[\w\-. :/]+", name) for name in metrics["test"])  # MLflow 允许的指标名
    assert set(metrics) == {"valid", "test"} and {"recall_5", "recall_20", "ndcg_5", "coverage_20"} <= set(metrics["test"])


def test_run_dirs(built):
    assert recall_seeds(built, "pop") == [0] and recall_seeds(built, "tt") == list(built.seeds)
    other = work_cfg(built.work_dir, "recall.itemcf_decays=[0.5]")
    assert recall_run_dir(built, "pop", 0) == recall_run_dir(other, "pop", 0)
    assert recall_run_dir(built, "itemcf", 0) != recall_run_dir(other, "itemcf", 0)
