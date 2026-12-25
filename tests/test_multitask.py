"""多目标网络结构与损失"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from feedrec.config import load_config
from feedrec.rank.losses import log_mse, masked_bce, quantile_mse, wlr_loss
from feedrec.rank.multitask import PLE, Encoder, build_net, count_params

NAN = float("nan")


def _fake_pipe(n_dense, n_sparse):
    sparse = [f"f{i}" for i in range(n_sparse - 1)] + ["tab_idx"]
    return SimpleNamespace(dense=[f"d{i}" for i in range(n_dense)], sparse=sparse,
                           vocab_sizes=dict.fromkeys(sparse, 5))


@pytest.mark.parametrize("model, n_tasks, expected", [
    ("single", 1, 150_145), ("wt_log", 1, 150_145), ("mmoe", 4, 149_476), ("ple", 4, 147_234)])
def test_param_counts_are_aligned(model, n_tasks, expected):
    net = build_net(load_config("pure"), model, _fake_pipe(45, 12), n_tasks)
    counts = count_params(net)
    assert counts["non_embedding"] == expected
    assert counts["total"] == expected + 12 * 5 * 16


def test_tab_gate_keeps_params_aligned():
    net = build_net(load_config("pure"), "mmoe_tab", _fake_pipe(45, 12), 4)
    assert abs(count_params(net)["non_embedding"] / 149_476 - 1) < 0.05


@pytest.mark.parametrize("model", ["single", "mmoe", "mmoe_tab", "ple"])
def test_output_shape(cfg, pipe, model):
    net = build_net(cfg, model, pipe, 4)
    out = net(torch.randn(6, len(pipe.dense)), torch.ones(6, len(pipe.sparse), dtype=torch.long))
    assert out.shape == (6, 4) and out.isfinite().all()


def test_unknown_index_has_zero_embedding():
    x = Encoder(2, [5, 7], 4)(torch.zeros(1, 2), torch.tensor([[0, 3]]))
    assert x[0, 2:6].abs().sum() == 0 and x[0, 6:].abs().sum() > 0


def test_tab_gate_is_identity_at_init_then_depends_on_tab():
    enc, plain = Encoder(2, [5, 5, 5], 4, tab_index=1), Encoder(2, [5, 5, 5], 4)
    plain.embedding.load_state_dict(enc.embedding.state_dict())
    a, b, d = torch.tensor([[1, 1, 2]]), torch.tensor([[1, 3, 2]]), torch.zeros(1, 2)
    assert torch.allclose(enc(d, a), plain(d, a))
    nn.init.normal_(enc.tab_scale.weight, std=100.0)
    assert not torch.allclose(enc(d, a)[:, 2:6], enc(d, b)[:, 2:6])  # 非 tab 特征也随 tab 变化


def test_ple_specific_expert_isolated():
    """第 2 层中，目标 0 的损失不给目标 1 的专属专家带来梯度；第 1 层的共享门会用到全部专家"""
    net = PLE(Encoder(2, [5, 5], 4), 2, 1, 1, 8, 6, [4], 0.0)
    net(torch.randn(8, 2), torch.randint(1, 5, (8, 2)))[:, 0].square().sum().backward()

    def grad(module):
        return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)

    assert grad(net.level2.specific[1]) == 0
    assert grad(net.level2.specific[0]) > 0 and grad(net.level2.shared) > 0
    assert grad(net.level1.specific[1]) > 0


def test_masked_bce_ignores_undefined():
    out = torch.randn(4, 2)
    y = torch.tensor([[1., NAN], [0., NAN], [1., 1.], [0., NAN]])
    want = bce(out[:, 0], y[:, 0]) + bce(out[2:3, 1], y[2:3, 1])
    assert torch.isclose(masked_bce(out, y), want)


def test_masked_bce_all_undefined_is_finite():
    out = torch.randn(4, 2, requires_grad=True)
    loss = masked_bce(out, torch.tensor([[1., NAN]] * 4))
    loss.backward()
    assert loss.isfinite() and out.grad.isfinite().all() and out.grad[:, 1].abs().sum() == 0


def test_wlr_optimum_overestimates_mean():
    """最优几率 = 正样本时长之和 / 负样本数，正样本多时明显高于平均时长"""
    y = torch.tensor([[1., 20.], [1., 10.], [0., 2.], [0., 1.]])
    logit = torch.full((4, 1), math.log(30 / 2), requires_grad=True)
    wlr_loss(logit, y).backward()
    assert abs(logit.grad.sum()) < 1e-5 and 30 / 2 > y[:, 1].mean()


def test_regression_losses_known_values():
    assert log_mse(torch.tensor([[math.log(3)]]), torch.tensor([2.])).item() == pytest.approx(0, abs=1e-10)
    assert quantile_mse(torch.zeros(2, 1), torch.tensor([0.5, 1.0])).item() == pytest.approx(0.125)
