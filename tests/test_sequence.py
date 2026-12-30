from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from conftest import work_cfg

from feedrec.config import load_config
from feedrec.eval.m4_runs import SeqVariant, seq_run_dir, seq_variants
from feedrec.eval.rank_metrics import compute_auc
from feedrec.eval.results import load_predictions, load_result
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.sequence import build_sequence_data, load_events, load_pointers
from feedrec.features.store import feature_dir
from feedrec.rank.multitask import count_params
from feedrec.rank.sequence import (
    SeqData,
    SeqNet,
    gap_bucket,
    permute_outcomes,
    placebo,
    run_sequence,
    select_window,
)
from feedrec.rank.trainer import TensorData, predict, train_model

L = torch.tensor


# ---- 取窗口 ----


def _window(cat, query, span, k, start=0, end=None):
    pos, ok = select_window(L(cat), L([start]), L([len(cat) if end is None else end]), L([query]), span, k)
    return sorted(pos[ok].tolist())


def test_window_of_top_k_is_the_most_recent():
    """span == k 时与类目无关，等价于 DIN"""
    for query in (7, 1, 0):
        assert _window([7, 1, 7, 2, 2, 7, 1], query, 4, 4) == [3, 4, 5, 6]


def test_window_prefers_category_then_recency():
    assert _window([7, 1, 7, 2, 2], 7, 5, 3) == [0, 2, 4]


def test_window_ignores_same_category_outside_span():
    assert _window([7, 1, 1, 2, 2], 7, 4, 2) == [3, 4]


def test_window_never_crosses_the_user_boundary():
    assert _window([7, 7, 7, 2, 7], 7, 5, 4, start=3) == [3, 4]
    assert _window([7, 7, 7], 7, 3, 3, start=2, end=2) == []


def test_unknown_category_falls_back_to_recency():
    assert _window([0, 0, 3, 3, 3], 0, 5, 2) == [3, 4]


def test_time_gap_buckets():
    minutes = L([0, 1, 3, 31 * 24 * 60])
    assert gap_bucket(minutes * 60_000).tolist() == [0, 1, 2, 15]


# ---- 网络 ----


def _toy_pipe(n_cat=4, n_video=50):
    return SimpleNamespace(dense=["d"], sparse=["video_id_idx", "author_id_idx", "cat1_idx"],
                           vocab_sizes={"video_id_idx": n_video, "author_id_idx": 5, "cat1_idx": n_cat})


def _toy(n=4000, seed=0):
    """每条样本自成一个用户，历史中 3 个类目各一条；标签由同类目那条是否长播决定，另有 5% 噪声"""
    rng = np.random.default_rng(seed)
    cats = np.argsort(rng.random((n, 3)), axis=1) + 1
    long = rng.integers(0, 2, (n, 3))
    query = rng.integers(1, 4, n)
    y = long[cats == query[:, None]] ^ (rng.random(n) < 0.05)
    events = pl.DataFrame({
        "user_id": np.repeat(np.arange(n), 3), "day": 0, "time_ms": np.tile([0, 60_000, 120_000], n),
        "feedback": np.where(long.ravel() == 1, 4, 1), "long_view": long.ravel(),
        "video_id_idx": rng.integers(1, 50, 3 * n), "author_id_idx": rng.integers(1, 5, 3 * n), "cat1_idx": cats.ravel()})
    start = np.arange(n) * 3
    sparse = np.stack([rng.integers(1, 50, n), rng.integers(1, 5, n), query, start, start + 3, np.full(n, 10**7)], 1)
    return events, TensorData(torch.tensor(rng.normal(size=(n, 1)), dtype=torch.float32), torch.tensor(sparse),
                              torch.tensor(y, dtype=torch.float32), np.arange(n) // 50, np.zeros(n))


@pytest.fixture
def toy_cfg():
    return load_config("smoke")


def _net(toy_cfg, events, span, pipe=None):
    torch.manual_seed(0)
    net = SeqNet(toy_cfg, pipe or _toy_pipe(), span)
    net.set_events(events)
    return net


def test_all_variants_have_equal_params(toy_cfg):
    events, _ = _toy(10)
    assert len({count_params(_net(toy_cfg, events, s))["total"] for s in (0, 5, 60)}) == 1


def test_empty_history_gives_zero_vector_and_finite_output(toy_cfg):
    events, data = _toy(10)
    sparse = data.sparse.clone()
    sparse[:, 4] = sparse[:, 3]  # 区间为空
    net = _net(toy_cfg, events, 5).eval()
    assert net.history(sparse).abs().sum() == 0
    out = net(data.dense, sparse)
    assert out.shape == (10,) and out.isfinite().all()
    assert torch.equal(out, _net(toy_cfg, events, 0).eval()(data.dense, data.sparse))


def test_events_outside_the_window_do_not_matter(toy_cfg):
    events, data = _toy(10)
    one = data._replace(dense=data.dense[[4]], sparse=data.sparse[[4]])
    inside = pl.int_range(pl.len()).is_between(12, 14)
    noisy = events.with_columns(feedback=pl.when(inside).then("feedback").otherwise(5 - pl.col("feedback")),
                                cat1_idx=pl.when(inside).then("cat1_idx").otherwise(pl.lit(1)))
    a, b = (_net(toy_cfg, e, 5).eval()(one.dense, one.sparse) for e in (events, noisy))
    assert torch.equal(a, b)
    flipped = events.with_columns(feedback=5 - pl.col("feedback"))
    assert not torch.equal(a, _net(toy_cfg, flipped, 5).eval()(one.dense, one.sparse))


def test_events_are_not_in_the_state_dict(toy_cfg):
    events, _ = _toy(10)
    state = _net(toy_cfg, events, 5).state_dict()
    assert sum(v.numel() for v in state.values()) < 60_000 and not any("event" in k for k in state)


def test_model_learns_from_history(toy_cfg, tmp_path):
    toy_cfg.net.epochs, toy_cfg.net.batch_size, toy_cfg.net.lr, toy_cfg.net.dropout = 12, 256, 0.01, 0.0
    auc = {}
    for span in (0, 5):
        (events, train), (events_v, valid) = _toy(4000, 0), _toy(2000, 1)
        both = pl.concat([events, events_v])
        shift = L([0, 0, 0, events.height, events.height, 0])
        valid = valid._replace(sparse=valid.sparse + shift)
        net = _net(toy_cfg, both, span)
        train_model(net, train, valid, toy_cfg.net, tmp_path / str(span), 0)
        auc[span] = compute_auc(valid.y.numpy(), predict(net.cpu(), valid, 1000))
    assert auc[5] > 0.75 and abs(auc[0] - 0.5) < 0.05, auc


# ---- 各组与运行目录 ----


def test_variants(toy_cfg):
    assert [v.name for v in seq_variants(load_config("1k"))] == ["seq0", "seq50", "seq200", "seq1000", "seq50_rt"]
    assert seq_variants(toy_cfg)[-1] == SeqVariant("seq5_rt", 5, True)


@pytest.fixture(scope="module")
def seq_work(feature_work, tmp_path_factory):
    import shutil
    work = tmp_path_factory.mktemp("seq") / "work"
    shutil.copytree(feature_work, work)
    c = work_cfg(work, "seeds=[42]", "net.epochs=1")
    build_sequence_data(c)
    return c


@pytest.fixture(scope="module")
def data(seq_work):
    return SeqData(seq_work, FeaturePipeline.load(feature_dir(seq_work) / "pipeline", tables=False))


def test_changing_spans_does_not_rename_other_runs(seq_work):
    other = work_cfg(seq_work.work_dir, "net.epochs=1", "seq.spans=[5,20,90]")
    old, new = ({v.name: seq_run_dir(c, v, 42) for v in seq_variants(c)} for c in (seq_work, other))
    assert all(old[k] == new[k] for k in ("seq0", "seq5", "seq20", "seq5_rt")) and "seq90" in new
    assert len(set(old.values())) == 5
    changed = work_cfg(seq_work.work_dir, "net.epochs=1", "seq.top_k=4")
    assert seq_run_dir(changed, SeqVariant("seq5", 5, False), 42) != old["seq5"]


@pytest.fixture(scope="module")
def trained(seq_work, data):
    for v in seq_variants(seq_work):
        for stage in ("valid", "test"):
            run_sequence(data, v, 42, stage)
    return seq_work, data


def test_runs_write_predictions_and_history(trained):
    cfg, _ = trained
    for v in seq_variants(cfg):
        path = seq_run_dir(cfg, v, 42)
        assert path.name.startswith(f"{v.name}-long_view-s42-")
        for split in ("valid", "test_biased", "test_random"):
            pred = load_predictions(path, split)
            assert pred.columns == ["user_id", "date", "y", "score"]
            assert pred["y"].equals(pl.read_parquet(feature_dir(cfg) / f"{split}.parquet")["long_view"], check_names=False)
        assert math.isfinite(load_result(path)["metrics"]["test_biased"]["gauc"])
        assert len(json.loads((path / "history.json").read_text())["valid_score"]) == 1
        assert not list(path.glob("ckpt*"))


def test_resume_skips_finished_runs(trained, monkeypatch):
    cfg, data = trained
    monkeypatch.setattr("feedrec.rank.sequence.train_model", lambda *a, **k: pytest.fail("不应重训"))
    for v in seq_variants(cfg):
        run_sequence(data, v, 42, "valid")


def test_realtime_uses_same_day_history(trained):
    cfg, data = trained
    day, rt = (data.tensors("valid", realtime=r).sparse for r in (False, True))
    ptr = load_pointers(cfg, "valid")
    assert day[:, -2].tolist() == ptr["seq_end"].to_list() and rt[:, -2].tolist() == ptr["seq_end_rt"].to_list()


# ---- 打乱检验 ----


def test_permutation_keeps_daily_counts_and_pairs(trained):
    events = load_events(trained[0])
    out = permute_outcomes(events, seed=1)
    count = lambda e: e.group_by("user_id", "day", "feedback", "long_view").len().sort(pl.all())  # noqa: E731
    assert count(out).equals(count(events))
    same = ["user_id", "day", "time_ms", "video_id_idx", "author_id_idx", "cat1_idx"]
    assert out.select(same).equals(events.select(same))
    assert not out["feedback"].equals(events["feedback"])


def test_placebo_labels_follow_the_permuted_events(trained):
    cfg, data = trained
    v = seq_variants(cfg)[-1]
    placebo(data, v, 42)
    got = pl.read_parquet(seq_run_dir(cfg, v, 42) / "placebo.parquet")
    want = permute_outcomes(load_events(cfg), 42)["long_view"][load_pointers(cfg, "valid")["event_row"]]
    assert got["y"].to_list() == want.to_list()
    real = load_predictions(seq_run_dir(cfg, v, 42), "valid")
    assert not got["score"].equals(real["score"]) and got["user_id"].equals(real["user_id"])
