from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from feedrec.eval.rank_metrics import gauc, user_day_auc
from feedrec.rank import trainer
from feedrec.rank.deepfm import DeepFM
from feedrec.rank.trainer import DeepFMRanker, to_tensors, train_model


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    """本机测试只用 CPU：MPS 上断点续训无法逐位复现"""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer, "pick_device", lambda: torch.device("cpu"))
        yield


@pytest.fixture(scope="module")
def data(feats, pipe):
    return [to_tensors(feats[s], pipe.dense, pipe.sparse, "long_view") for s in ("train", "valid")]


def _cfg(cfg, **kw):
    from omegaconf import OmegaConf
    return OmegaConf.merge(cfg.deepfm, kw)


def _model(cfg, pipe):
    torch.manual_seed(0)
    return DeepFM(len(pipe.dense), [pipe.vocab_sizes[c] for c in pipe.sparse], 8, [32, 16], 0.3)


def _state(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_unknown_index_has_zero_embedding():
    m = DeepFM(2, [5, 7], embedding_dim=4, hidden=[8], dropout=0.0)
    emb = m.embed(torch.tensor([[0, 3], [2, 0]]))
    assert emb.shape == (2, 2, 4)
    assert emb[0, 0].abs().sum() == 0 and emb[1, 1].abs().sum() == 0
    assert emb[0, 1].abs().sum() > 0


def test_features_do_not_share_embeddings():
    m = DeepFM(1, [5, 5], embedding_dim=4, hidden=[8], dropout=0.0)
    emb = m.embed(torch.tensor([[3, 3]]))
    assert not torch.equal(emb[0, 0], emb[0, 1])


def test_tensors_keep_raw_user_id(feats, pipe):
    """冷启动用户的词表编号都是 0，用它分组会并成一个假用户"""
    df = feats["valid"].with_columns(user_id_idx=pl.lit(0, dtype=pl.Int32))
    t = to_tensors(df, pipe.dense, pipe.sparse, "long_view")
    np.testing.assert_array_equal(t.user_id, df["user_id"].to_numpy())


def test_restores_best_even_without_early_stop(cfg, pipe, data, tmp_path, monkeypatch):
    scores, seen = iter([0.6, 0.7, 0.5]), []

    def fake(model, valid, batch_size):
        seen.append(_state(model))
        return next(scores)

    monkeypatch.setattr(trainer, "_valid_score", fake)
    m = _model(cfg, pipe)
    hist = train_model(m, *data, _cfg(cfg, epochs=3, patience=5), tmp_path, seed=1)
    assert len(seen) == 3 and hist["valid_score"] == [0.6, 0.7, 0.5]
    assert _same(m.state_dict(), seen[1]) and not _same(seen[1], seen[2])


def test_early_stops(cfg, pipe, data, tmp_path, monkeypatch):
    scores = iter([0.7, 0.6, 0.5, 0.9])
    monkeypatch.setattr(trainer, "_valid_score", lambda *a: next(scores))
    hist = train_model(_model(cfg, pipe), *data, _cfg(cfg, epochs=10, patience=2), tmp_path, seed=1)
    assert len(hist["valid_score"]) == 3


def test_resume_equals_uninterrupted(cfg, pipe, data, tmp_path):
    full = _model(cfg, pipe)
    train_model(full, *data, _cfg(cfg, epochs=4, patience=9), tmp_path / "a", seed=1)
    train_model(_model(cfg, pipe), *data, _cfg(cfg, epochs=2, patience=9), tmp_path / "b", seed=1)
    torch.rand(100)  # 扰动全局随机数，模拟新进程
    resumed = _model(cfg, pipe)
    hist = train_model(resumed, *data, _cfg(cfg, epochs=4, patience=9), tmp_path / "b", seed=1)
    assert len(hist["valid_score"]) == 4
    assert _same(full.state_dict(), resumed.state_dict())


def test_corrupt_checkpoint_restarts(cfg, pipe, data, tmp_path):
    (tmp_path / "last.pt").write_bytes(b"half written")
    hist = train_model(_model(cfg, pipe), *data, _cfg(cfg, epochs=1), tmp_path, seed=1)
    assert len(hist["valid_score"]) == 1


def test_valid_score_falls_back_when_no_valid_user(cfg, pipe, data):
    """极稀疏目标可能没有同时含正负样本的用户，此时退回全局 AUC，不能是 nan"""
    v = data[1]
    lonely = v._replace(user_id=np.arange(v.y.shape[0]))
    assert 0 <= trainer._valid_score(_model(cfg, pipe), lonely, 512) <= 1


def test_ranker_learns_and_roundtrips(cfg, feats, pipe, tmp_path):
    r = DeepFMRanker(cfg, pipe)
    r.checkpoint_dir = tmp_path
    r.fit(feats["train"], feats["valid"], "long_view", seed=42)
    p = r.predict(feats["valid"])
    v = feats["valid"]
    assert 0 <= p.min() and p.max() <= 1
    assert gauc(user_day_auc(v["long_view"].to_numpy(), p, v["user_id"].to_numpy(), v["date"].to_numpy())) > 0.55
    r.save(tmp_path)
    assert not (tmp_path / "last.pt").exists()
    np.testing.assert_array_equal(DeepFMRanker(cfg, pipe).load(tmp_path).predict(v), p)
    with pytest.raises(FileNotFoundError, match="stage=valid"):
        DeepFMRanker(cfg, pipe).load(tmp_path / "none")


def test_t4_uses_fp16_not_emulated_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert trainer._amp_dtype(torch.device("cuda")) == torch.float16


def test_scaler_state_from_other_gpu_type():
    """在支持 bf16 的卡上存的检查点没有 scaler 状态，换到 T4 续训不应报错"""
    trainer._restore_scaler(torch.amp.GradScaler("cpu", enabled=True), {})


def test_default_loss_and_score_unchanged(cfg, pipe, data, tmp_path):
    a, b, c = _model(cfg, pipe), _model(cfg, pipe), _cfg(cfg, epochs=2)
    torch.manual_seed(5)
    train_model(a, *data, c, tmp_path / "a", seed=1)
    torch.manual_seed(5)
    train_model(b, *data, c, tmp_path / "b", seed=1,
                loss_fn=torch.nn.BCEWithLogitsLoss(), score_fn=trainer._valid_score)
    assert _same(a.state_dict(), b.state_dict())


def test_multi_target_tensors_mark_undefined_as_nan(feats, pipe):
    df = feats["valid"]
    t = to_tensors(df, pipe.dense, pipe.sparse, ["is_click", "is_skip"])
    assert t.y.shape == (df.height, 2) and t.y[:, 1].isnan().sum() == df["is_skip"].null_count() > 0
