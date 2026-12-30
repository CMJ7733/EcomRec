from __future__ import annotations

import dataclasses
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from conftest import work_cfg
from test_recall_data import _apr, _corpus

from feedrec.eval.m4_runs import recall_run_dir
from feedrec.eval.recall_metrics import summarize
from feedrec.eval.results import is_done, load_predictions
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir
from feedrec.features.text import build_text_vectors, make_encoder
from feedrec.quality.contracts import DataContractViolation
from feedrec.recall.data import check_recs, day_number
from feedrec.recall.two_tower import (
    RecallData,
    known_positives,
    log_sampling_prob,
    recommend,
    run_two_tower,
    sampled_logits,
)

L = torch.tensor
D = date(2022, 4, 30)


def _pipe(cfg):
    return FeaturePipeline.load(feature_dir(cfg) / "pipeline", tables=False)


# ---- 负样本与损失 ----


def test_known_positives_are_never_negatives():
    """两行：用户 0 的正样本为 10，用户 1 的为 12。均匀负样本为 13、14、10。
    用户 0 在别的批次长播过 12 和 13；用户 1 没有其他正例。"""
    user, cand = L([0, 1]), L([10, 12, 13, 14, 10])
    known = known_positives(user, cand, L([0, 0, 0, 1]), L([10, 12, 13, 12]), 2, 20)
    assert known.tolist() == [[True, True, True, False, True], [False, True, False, False, False]]
    logits = sampled_logits(torch.eye(2), torch.randn(5, 2), known, torch.zeros(5), 0.05)
    p = logits.softmax(1)
    assert p[0, 1:3].tolist() == [0, 0] and p[0, 4] == 0  # 他人的正样本、均匀负样本、与本行相同的视频
    assert (p.diagonal() > 0).all() and p[0, 3] > 0 and (p[1] > 0).all()


def test_known_positives_match_pairwise_lookup():
    rng = np.random.default_rng(0)
    pairs = np.unique(rng.integers(0, [20, 60], (300, 2)), axis=0)
    user, cand = rng.integers(0, 20, 40), rng.integers(0, 60, 90)
    table = {tuple(p) for p in pairs.tolist()}
    got = known_positives(L(user), L(cand), L(pairs[:, 0]), L(pairs[:, 1]), 20, 60)
    assert got.tolist() == [[(u, i) in table for i in cand.tolist()] for u in user.tolist()]


def test_logq_correction_by_hand():
    """正样本为 [0, 0, 1]，负样本池为 {0, 1, 2, 3}，批 1、均匀 3"""
    q = log_sampling_prob(np.array([0, 0, 1]), np.arange(4), n_items=5, batch=1, uniform=3).exp()
    assert q[:4].tolist() == pytest.approx([.25 * 2 / 3 + .75 / 4, .25 / 3 + .75 / 4, .75 / 4, .75 / 4])
    logits = sampled_logits(L([[1., 0.]]), L([[0.6, 0.8]]), L([[False]]), L([-2.0]), 0.5)
    assert logits.item() == pytest.approx(0.6 / 0.5 + 2)


# ---- 检索 ----


def test_recommend_matches_brute_force():
    rng = np.random.default_rng(0)
    rows = [(int(rng.integers(6)), int(rng.integers(40)), _apr(int(rng.integers(20, 30))), int(rng.random() < .5), 0)
            for _ in range(100)] + [(u, 40 + u, D, 1, 0) for u in range(6)]
    upload = dict.fromkeys(range(46), _apr(1)) | {3: date(2022, 5, 2), 45: None}
    c = _corpus(rows, upload)
    u = torch.nn.functional.normalize(torch.randn(c.queries.height, 8), dim=1)
    v = torch.nn.functional.normalize(torch.randn(c.library.height, 8), dim=1)
    recs = recommend(u, v, c, 10)
    check_recs(recs, c)
    assert recs.equals(recommend(u, v, c, 10, chunk=1))
    score = (u @ v.T).numpy()
    for i, (user, d) in enumerate(c.queries.iter_rows()):
        bad = set(c.blocked(user, day_number(d)).tolist()) | set(np.flatnonzero(c.avail_day > day_number(d)).tolist())
        want = [j for j in np.argsort(-score[i]).tolist() if j not in bad][:10]
        assert recs.filter(pl.col("user_id") == user)["item"].to_list() == want


def test_recommend_drops_forbidden_items_when_too_few_remain():
    c = _corpus([(1, 1, _apr(20), 0, 0), (1, 2, D, 1, 0)], dict.fromkeys((1, 2), _apr(1)))
    assert recommend(torch.ones(1, 2), torch.ones(2, 2), c, 5)["item"].to_list() == [1]


# ---- 训练数据与网络 ----


@pytest.fixture(scope="module")
def cfg_r(feature_work):
    return work_cfg(feature_work, "seeds=[42]")


@pytest.fixture(scope="module")
def data(cfg_r):
    return RecallData(cfg_r, _pipe(cfg_r), "valid")


def test_logq_strength_scales_the_correction(feature_work, data):
    def log_q(strength):
        cfg = work_cfg(feature_work, "seeds=[42]", f"recall.two_tower.logq={strength}")
        return RecallData(cfg, data.pipe, "valid", data.corpus).net("tt").log_q

    full = log_q(1.0)
    assert (full < 0).all()
    assert torch.allclose(log_q(0.5), full / 2) and (log_q(0.0) == 0).all()


def test_training_uses_only_the_training_period(data):
    lo, hi = day_number(_apr(11)), day_number(_apr(24))
    rows = data.train_rows(seed=0)
    assert rows["day"].is_between(lo, hi).all() and rows.height > 0
    avail = data.corpus.avail_day
    assert set(data.pool.tolist()) == set(np.flatnonzero(avail <= hi).tolist())
    fresh = data.corpus.library.filter(pl.col("upload_dt") > _apr(24))["item"].to_list()
    assert fresh and not set(fresh) & set(data.pool.tolist())


def test_hard_negatives_are_same_day_and_never_liked(data, tables):
    rows = data.train_rows(seed=0).filter(pl.col("hard") >= 0)
    assert rows.height > 0
    ids = data.corpus.library["video_id"].to_numpy()
    log = tables[0].filter(pl.col("is_rand") == 0)
    past = log.filter((pl.col("date") <= _apr(24)) & (pl.col("long_view") == 1))
    shown = set(log.filter(pl.col("long_view") == 0).select(
        "user_id", pl.col("date").cast(pl.Date).to_physical().cast(pl.Int64), "video_id").rows())
    liked = set(past.select("user_id", "video_id").rows())
    for user, day, hard in rows.select("user_id", "day", "hard").head(500).iter_rows():
        assert (user, day, int(ids[hard])) in shown and (user, int(ids[hard])) not in liked


def test_history_stops_before_the_query_day(data):
    """改动查询日当天及以后的长播，用户向量不变；改动之前的则会变"""
    torch.manual_seed(0)
    d = data.corpus.queries["date"].max()
    keep = (data.corpus.queries["date"] == d).to_numpy()

    def vectors(change):
        pos = data.corpus.positives.with_columns(item=pl.when(change).then(0).otherwise("item"))
        other = dataclasses.replace(data.corpus, positives=pos)
        torch.manual_seed(0)
        net = data.net("tt").eval()
        net.set_history(pos)
        return net.encode_user(data.query_rows(other)).detach()[keep]

    base = vectors(pl.lit(False))
    assert torch.equal(base, vectors(pl.col("day") >= day_number(d)))
    assert not torch.equal(base, vectors(pl.col("day") < day_number(d)))


def test_empty_history_is_finite(data):
    net = data.net("tt").eval()
    u = net.encode_user(L([[1, 5, 5], [0, 0, 0]]))
    assert u.isfinite().all() and u.norm(dim=1).tolist() == pytest.approx([1, 1])


def test_hard_term_is_zero_without_hard_negatives(data):
    net = data.net("tt_hard")
    rows = data.train_tensors(seed=0).sparse[:32].cpu()
    none = rows.clone()
    none[:, 4] = -1
    out = {}
    for name, sparse, weight in (("with", rows, 1.0), ("none", none, 1.0), ("off", rows, 0.0)):
        net.hard_weight = weight
        torch.manual_seed(0)
        out[name] = net(torch.zeros(32, 0), sparse)
    assert torch.equal(out["none"], out["off"])
    has = rows[:, 4] >= 0
    assert has.any() and (out["with"][has] > out["off"][has]).all()


# ---- 运行 ----


def test_beats_random_on_learnable_data(built):
    """合成数据中 user % 5 == video % 5 时更易长播"""
    built.recall.two_tower.epochs, built.recall.two_tower.lr, built.seeds = 10, 0.01, [42]
    data = RecallData(built, _pipe(built), "valid")
    run_two_tower(data, "tt", 42, "valid")
    c, path = data.corpus, recall_run_dir(built, "tt", 42)
    rng = torch.Generator().manual_seed(0)
    random = recommend(torch.randn(c.queries.height, 8, generator=rng), torch.randn(c.library.height, 8, generator=rng), c, 20)
    got, base = (summarize(r, c.truth, c.library.height, [20])["recall_20"] for r in (load_predictions(path, "valid"), random))
    assert got > 1.2 * base, (got, base)
    assert not list(path.glob("ckpt*")) and len(json.loads((path / "history.json").read_text())["valid_score"]) >= 1


def test_test_stage_saves_vectors_for_the_index_benchmark(built):
    built.seeds = [42]
    run_two_tower(RecallData(built, _pipe(built), "valid"), "tt", 42, "valid")
    data = RecallData(built, _pipe(built), "test")
    run_two_tower(data, "tt", 42, "test")
    path = recall_run_dir(built, "tt", 42)
    items, queries = np.load(path / "item_vec.npy"), np.load(path / "query_vec.npy")
    assert items.shape == (data.corpus.library.height, 16) and queries.shape == (data.corpus.queries.height, 16)
    assert is_done(path, "test") and items.dtype == np.float16
    check_recs(load_predictions(path, "test"), data.corpus)


def test_text_variant_requires_vectors(built, interim_dir):
    built.seeds = [42]
    shutil.copy(interim_dir / "captions.parquet", Path(built.work_dir) / "interim")
    with pytest.raises(DataContractViolation, match="12_text_vectors"):
        recall_run_dir(built, "tt_text", 42)
    data = RecallData(built, _pipe(built), "valid")
    build_text_vectors(built, data.corpus.library, np.arange(200), make_encoder(built))
    run_two_tower(data, "tt_text", 42, "valid")
    assert is_done(recall_run_dir(built, "tt_text", 42), "valid")


def test_resume_from_checkpoint_equals_uninterrupted(built, tmp_path, monkeypatch):
    for module in ("feedrec.recall.two_tower", "feedrec.rank.trainer"):  # MPS 的结果本身有末位抖动
        monkeypatch.setattr(f"{module}.pick_device", lambda: torch.device("cpu"))
    built.seeds = [42]
    data = RecallData(built, _pipe(built), "valid")
    run_two_tower(data, "tt", 42, "valid")
    path = recall_run_dir(built, "tt", 42)
    whole = load_predictions(path, "valid")
    path.rename(tmp_path / "whole")

    from feedrec.recall import two_tower
    calls, score = [], two_tower.valid_recall

    def stop_after_first_epoch(*a):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return score(*a)

    monkeypatch.setattr(two_tower, "valid_recall", stop_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        run_two_tower(data, "tt", 42, "valid")
    monkeypatch.setattr(two_tower, "valid_recall", score)
    assert (path / "ckpt/last.pt").exists()
    run_two_tower(data, "tt", 42, "valid")
    assert load_predictions(path, "valid").equals(whole)


def test_params_of_one_variant_do_not_rename_others(built, monkeypatch):
    monkeypatch.setattr("feedrec.eval.m4_runs.text_id", lambda cfg: str(cfg.text.dim))
    names = lambda c: {m: recall_run_dir(c, m, 1) for m in ("pop", "itemcf", "tt", "tt_text", "tt_hard")}  # noqa: E731
    base = names(built)
    changed = lambda *o: {m for m, p in names(work_cfg(Path(built.work_dir), *o)).items() if p != base[m]}  # noqa: E731
    assert changed("recall.two_tower.hard_weight=2") == {"tt_hard"}
    assert changed("text.dim=4") == {"tt_text"}
    assert changed("recall.two_tower.dim=8") == {"tt", "tt_text", "tt_hard"}


def test_logits_keep_full_precision_under_autocast():
    """温度会把半精度的舍入误差放大 20 倍"""
    u = torch.nn.functional.normalize(torch.randn(64, 64), dim=1)
    v = torch.nn.functional.normalize(u.repeat(4, 1) + 0.05 * torch.randn(256, 64), dim=1)
    known = torch.zeros(64, 256, dtype=torch.bool)
    want = sampled_logits(u, v, known, torch.zeros(256), 0.05)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = sampled_logits(u, v, known, torch.zeros(256), 0.05)
    assert torch.equal(got, want)


def test_lost_vectors_are_rebuilt_by_the_test_stage(built):
    built.seeds = [42]
    run_two_tower(RecallData(built, _pipe(built), "valid"), "tt", 42, "valid")
    data = RecallData(built, _pipe(built), "test")
    run_two_tower(data, "tt", 42, "test")
    path = recall_run_dir(built, "tt", 42)
    before, recs = np.load(path / "item_vec.npy"), load_predictions(path, "test")
    (path / "item_vec.npy").unlink()
    run_two_tower(data, "tt", 42, "test")
    assert np.allclose(np.load(path / "item_vec.npy"), before, atol=1e-3) and load_predictions(path, "test").equals(recs)
