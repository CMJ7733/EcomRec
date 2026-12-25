"""MMR 打散测试"""
from __future__ import annotations

from feedrec.rerank.mmr import mmr_rerank


def test_mmr_lambda_1_pure_relevance():
    """λ=1 应严格按 score 降序，不考虑多样性"""
    cands = ["i1", "i2", "i3"]
    scores = {"i1": 0.9, "i2": 0.5, "i3": 0.3}
    cats = {"i1": "A", "i2": "A", "i3": "B"}
    out = mmr_rerank(cands, scores, cats, k=3, lambda_=1.0)
    assert out == ["i1", "i2", "i3"]


def test_mmr_lambda_0_pure_diversity():
    """λ=0：第 2 选起优先选与已选类目不同的候选"""
    cands = ["i1", "i2", "i3"]
    scores = {"i1": 0.9, "i2": 0.8, "i3": 0.3}
    cats = {"i1": "A", "i2": "A", "i3": "B"}
    out = mmr_rerank(cands, scores, cats, k=2, lambda_=0.0)
    assert out[0] == "i1"        # 第一个始终选最高分
    assert out[1] == "i3"        # 第二个选与 i1 类目不同的 i3


def test_mmr_empty_candidates():
    """空候选应返回空列表，不报错"""
    assert mmr_rerank([], {}, {}, k=5, lambda_=0.5) == []


def test_mmr_k_capped_by_candidates():
    """k 超过候选数时只返回所有候选"""
    out = mmr_rerank(["i1", "i2"], {"i1": 1.0, "i2": 0.5}, {"i1": "A", "i2": "B"},
                      k=10, lambda_=0.5)
    assert len(out) == 2
