"""纠偏各组的训练、选参与测试。LightGBM 不能与 torch 同进程，权重文件由测试直接写出"""
from __future__ import annotations

import json
import shutil
from datetime import date

import numpy as np
import polars as pl
import pytest
import torch
from conftest import work_cfg

from feedrec.eval import results
from feedrec.eval.debias_runs import (
    TESTED_GROUPS,
    Variant,
    debias_run_dir,
    select_variants,
    variants,
)
from feedrec.eval.report import check_runs
from feedrec.eval.results import is_done, load_predictions, load_result
from feedrec.features.debias import build_debias_features, debias_dir, density_key, load_debias
from feedrec.features.store import feature_dir
from feedrec.rank import debias, trainer
from feedrec.rank.debias import DebiasData, test_debias, train_debias
from feedrec.rank.losses import masked_bce, weighted_bce
from feedrec.utils.io import write_json

test_debias.__test__ = False  # 名字以 test_ 开头，但不是测试
KEYS = ["user_id", "video_id", "time_ms", "tab", "duration_ms"]


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer, "pick_device", lambda: torch.device("cpu"))
        mp.setattr(results, "_log_mlflow", lambda *a: None)
        yield


def _write_weights(cfg):
    tab = pl.read_parquet(feature_dir(cfg) / "train.parquet", columns=["tab"])["tab"]
    w = np.random.default_rng(0).lognormal(0, 2, tab.len())
    pl.DataFrame({"tab": tab, "weight": w}).select(
        weight=pl.when(pl.col("tab") == cfg.debias.tab).then("weight")).write_parquet(debias_dir(cfg) / "weights.parquet")
    write_json({"key": density_key(cfg), "auc": 0.7}, debias_dir(cfg) / "density.json")


@pytest.fixture(scope="module")
def data_work(feature_work, tmp_path_factory):
    work = tmp_path_factory.mktemp("debias_net") / "work"
    shutil.copytree(feature_work, work)
    cfg = work_cfg(work)
    build_debias_features(cfg)
    _write_weights(cfg)
    return work


@pytest.fixture(scope="module")
def trained_work(data_work, tmp_path_factory, pipe):
    work = tmp_path_factory.mktemp("debias_trained") / "work"
    shutil.copytree(data_work, work)
    train_debias(work_cfg(work), pipe)
    return work


@pytest.fixture
def dcfg(data_work, tmp_path):
    """有数据、没训练过"""
    shutil.copytree(data_work, tmp_path / "work")
    return work_cfg(tmp_path / "work", "debias.seeds=[42]")


@pytest.fixture
def trained(trained_work, tmp_path):
    shutil.copytree(trained_work, tmp_path / "work")
    return work_cfg(tmp_path / "work")


@pytest.fixture
def spy(monkeypatch):
    """记录每次训练的输入，不真正训练"""
    calls = []

    def fake(model, train, valid, net_cfg, ckpt_dir, seed, loss_fn, score_fn):
        calls.append({"dir": ckpt_dir.parent.name, "net": ckpt_dir.name, "train": train, "valid": valid, "cfg": net_cfg,
                      "init": {k: v.clone() for k, v in model.state_dict().items()}, "loss": loss_fn})
        with torch.no_grad():  # 让「训练后」的权重与初始值不同
            for p in model.parameters():
                p += 1
        return {"train_loss": [0.5], "valid_score": [0.5]}

    monkeypatch.setattr(debias, "train_model", fake)
    return calls


# ---- 训练数据 ----


def test_finetune_groups_have_equal_size_and_same_tab(dcfg):
    data = DebiasData(dcfg)
    (a, _), (b, _) = (data.rows(Variant(g, "lr0.001", 0.001), 42) for g in ("ft_rand", "ft_std"))
    assert a.height == b.height > 0
    assert set(a["tab"]) == set(b["tab"]) == {dcfg.debias.tab}
    main = pl.read_parquet(feature_dir(dcfg) / "train.parquet")
    assert a.join(load_debias(dcfg, "train_random"), on=KEYS, how="anti").height == 0
    assert b.join(main, on=KEYS, how="anti").height == 0
    assert b["date"].min() >= date(2022, 4, 22)


@pytest.mark.parametrize("smaller", ["train", "train_random"])
def test_either_traffic_may_be_the_smaller_one(dcfg, smaller):
    """真实数据随机流量更多，合成数据普通流量更多，两种情形都要取到等量"""
    data = DebiasData(dcfg)
    late = pl.col("date") >= date(2022, 4, 22)
    df = getattr(data, smaller)
    setattr(data, smaller, pl.concat([df.filter(~late), df.filter(late & (pl.col("tab") == 1)).head(50)]))
    assert [data.rows(Variant(g, "x", 0.1), 42)[0].height for g in ("ft_rand", "ft_std")] == [50, 50]


def test_finetune_sample_depends_only_on_seed(dcfg):
    data = DebiasData(dcfg)
    a, b, c = (data.rows(Variant("ft_std", f"lr{lr}", lr), s)[0].select(KEYS) for lr, s in ((0.1, 1), (0.2, 1), (0.1, 2)))
    r = [data.rows(Variant("ft_rand", "x", 0.1), s)[0].select(KEYS) for s in (1, 2)]
    assert a.equals(b)
    assert not a.equals(c) or not r[0].equals(r[1])  # 较大的一方随种子变化


def test_pretraining_never_sees_finetune_days(dcfg):
    rows, weights = DebiasData(dcfg).rows(Variant("pre", "-"), 42)
    assert rows["date"].max() == date(2022, 4, 21) and weights is None


def test_unweighted_group_keeps_every_training_row(dcfg):
    """与 M2 单塔用同一批样本，包括秒滑无定义的行"""
    rows, weights = DebiasData(dcfg).rows(Variant("none", "-"), 42)
    assert rows.equals(pl.read_parquet(feature_dir(dcfg) / "train.parquet")) and weights is None


def test_weight_group_uses_capped_weights(dcfg):
    rows, w = DebiasData(dcfg).rows(Variant("weight", "cap5", 5), 42)
    in_tab = (rows["tab"] == dcfg.debias.tab).to_numpy()
    assert w[in_tab].mean() == pytest.approx(1) and (w[~in_tab] == 1).all()


# ---- 损失 ----


def test_weighted_bce_reduces_to_masked_bce():
    out = torch.randn(50, 2)
    y = torch.randint(0, 2, (50, 2)).float()
    y[::3, 1] = float("nan")
    ones = torch.ones(50, 1)
    assert weighted_bce(out, torch.cat([y, ones], 1)) == pytest.approx(masked_bce(out, y).item())
    assert weighted_bce(out, torch.cat([y, ones * 1e-4], 1)) == pytest.approx(masked_bce(out, y).item(), rel=1e-4)


def test_weighted_bce_ignores_undefined_rows():
    """无定义样本的权重再大，也不影响损失"""
    out, y = torch.tensor([[1.0], [2.0]]), torch.tensor([[1.0, 1.0], [float("nan"), 1e6]])
    assert weighted_bce(out, y) == pytest.approx(masked_bce(out[:1], y[:1, :1]).item())


def test_weighted_bce_is_zero_not_nan_without_defined_rows():
    assert weighted_bce(torch.zeros(3, 1), torch.tensor([[float("nan"), 1.0]] * 3)) == 0


# ---- 训练编排 ----


def test_all_groups_early_stop_on_random_valid(dcfg, pipe, spy):
    train_debias(dcfg, pipe)
    valid = load_debias(dcfg, "valid_random")
    assert len(spy) == len(variants(dcfg)) * len(dcfg.debias.targets)
    for c in spy:
        assert np.array_equal(c["valid"].user_id, valid["user_id"].to_numpy())
        assert np.array_equal(c["valid"].date, valid["date"].to_numpy())


def test_finetune_starts_from_same_seed_pre(dcfg, pipe, spy):
    train_debias(dcfg, pipe)
    pre = torch.load(debias_run_dir(dcfg, Variant("pre", "-"), 42) / "net.pt")
    ft = [c for c in spy if c["dir"].startswith("debias_ft_")]
    assert len(ft) == 4 * len(dcfg.debias.targets)
    for c in ft:
        target = c["net"].removeprefix("ckpt_")
        assert all(torch.equal(c["init"][k], v.cpu()) for k, v in pre[target].items())
        assert c["cfg"].epochs == dcfg.debias.finetune.epochs and c["cfg"].batch_size == dcfg.net.batch_size
    assert {c["cfg"].lr for c in ft} == set(dcfg.debias.finetune.lrs)


def test_only_weight_group_uses_weights(dcfg, pipe, spy):
    train_debias(dcfg, pipe)
    for c in spy:
        weighted = c["dir"].startswith("debias_weight-")
        assert c["loss"] is (weighted_bce if weighted else masked_bce)
        assert c["train"].y.shape[1] == (2 if weighted else 1)


def test_target_without_positives_raises(dcfg, pipe, spy):
    f = debias_dir(dcfg) / "train_random.parquet"
    pl.read_parquet(f).with_columns(is_skip=pl.lit(0, dtype=pl.Int64)).write_parquet(f)
    with pytest.raises(ValueError, match="ft_rand.*is_skip"):
        train_debias(dcfg, pipe)


def test_only_random_valid_is_written(trained):
    for v in variants(trained):
        for s in trained.debias.seeds:
            path = debias_run_dir(trained, v, s)
            assert set(load_result(path)["metrics"]) == {"valid_random"} and not list(path.glob("ckpt_*"))
            pred = load_predictions(path, "valid_random")
            assert pred.height == load_debias(trained, "valid_random").height


def test_history_is_saved(trained):
    for v in variants(trained):
        h = json.loads((debias_run_dir(trained, v, 42) / "history.json").read_text(encoding="utf-8"))
        assert set(h) == set(trained.debias.targets)
        assert all(0 < len(x["valid_score"]) == len(x["train_loss"]) <= 2 for x in h.values())


def test_resume_skips_finished_runs(trained, pipe, monkeypatch):
    monkeypatch.setattr(debias, "train_model", lambda *a, **k: pytest.fail("不应重训"))
    train_debias(trained, pipe)


def test_unfinished_run_is_trained_again(trained, pipe):
    path = debias_run_dir(trained, Variant("none", "-"), 42)
    before = torch.load(path / "net.pt")
    (path / "result.json").unlink()
    train_debias(trained, pipe)
    after = torch.load(path / "net.pt")
    assert is_done(path, "valid_random")
    assert all(torch.equal(before[t][k], after[t][k]) for t in before for k in before[t])


# ---- 运行标识 ----


@pytest.mark.parametrize("override, changed", [
    ("debias.weight_caps=[7]", set()),
    ("debias.finetune.epochs=9", {"ft_rand", "ft_std"}),
    ("net.dropout=0.1", {"none", "pre", "weight", "ft_rand", "ft_std"}),
    ("n_boot=9", set()),
])
def test_only_affected_groups_change_directory(dcfg, override, changed):
    other = work_cfg(dcfg.work_dir, "debias.seeds=[42]", override)
    assert {v.group for v in variants(dcfg) if debias_run_dir(other, v, 42) != debias_run_dir(dcfg, v, 42)} == changed


def test_new_weights_only_invalidate_weight_group(dcfg):
    before = {v: debias_run_dir(dcfg, v, 42) for v in variants(dcfg)}
    f = debias_dir(dcfg) / "weights.parquet"
    pl.read_parquet(f).with_columns(pl.col("weight") * 2 + 1).write_parquet(f)
    assert {v.group for v, d in before.items() if debias_run_dir(dcfg, v, 42) != d} == {"weight"}


def test_variant_names(dcfg):
    pure = work_cfg(dcfg.work_dir, "debias.weight_caps=[5,20,null]")
    assert [(v.group, v.param) for v in variants(pure)] == [
        ("none", "-"), ("weight", "cap5"), ("weight", "cap20"), ("weight", "capnone"), ("pre", "-"),
        ("ft_rand", "lr0.001"), ("ft_rand", "lr0.0001"), ("ft_std", "lr0.001"), ("ft_std", "lr0.0001")]


# ---- 选参与测试 ----


def _set_metric(cfg, variant, split, **values):
    for s in cfg.debias.seeds:
        f = debias_run_dir(cfg, variant, s) / "result.json"
        r = json.loads(f.read_text(encoding="utf-8"))
        r["metrics"].setdefault(split, {}).update(values)
        write_json(r, f)


def test_selection_uses_long_view_only(trained):
    """改写点击、秒滑的验证指标，选中的参数不变；改写长播则跟着变"""
    first, second = (Variant("ft_rand", f"lr{lr:g}", lr) for lr in trained.debias.finetune.lrs)
    _set_metric(trained, first, "valid_random", **{"long_view/gauc": 0.6, "is_click/gauc": 0.1, "is_skip/gauc": 0.1})
    _set_metric(trained, second, "valid_random", **{"long_view/gauc": 0.5, "is_click/gauc": 0.9, "is_skip/gauc": 0.9})
    assert select_variants(trained)["ft_rand"] == first
    _set_metric(trained, second, "valid_random", **{"long_view/gauc": 0.7})
    assert select_variants(trained)["ft_rand"] == second


def test_selection_ignores_test_metrics(trained):
    before = select_variants(trained)
    for v in variants(trained):
        _set_metric(trained, v, "test_random", **{"long_view/gauc": 0.0 if v in before.values() else 1.0})
    assert select_variants(trained) == before and set(before) == set(TESTED_GROUPS)


def test_selection_needs_every_run_and_metric(trained):
    v = Variant("ft_std", "lr0.001", 0.001)
    _set_metric(trained, v, "valid_random", **{"long_view/gauc": None})
    with pytest.raises(ValueError, match="ft_std-lr0.001"):
        select_variants(trained)
    (debias_run_dir(trained, v, 2026) / "result.json").unlink()
    with pytest.raises(FileNotFoundError, match="ft_std-lr0.001-s2026"):
        select_variants(trained)


def test_only_selected_variants_are_tested(trained, pipe, monkeypatch):
    monkeypatch.setattr(debias, "train_model", lambda *a, **k: pytest.fail("测试阶段不应训练"))
    test_debias(trained, pipe)
    chosen = set(select_variants(trained).values())
    for v in variants(trained):
        for s in trained.debias.seeds:
            path = debias_run_dir(trained, v, s)
            assert all(is_done(path, sp) == (v in chosen) for sp in ("test_biased", "test_random"))
    monkeypatch.setattr(debias, "predict_split", lambda *a: pytest.fail("已测试过，不应重算"))
    test_debias(trained, pipe)


def test_mixed_training_commits_are_rejected(trained, pipe):
    """同组不同种子的 valid_random 来自不同提交时必须报错"""
    test_debias(trained, pipe)
    v = Variant("none", "-")
    runs = {("none", s): debias_run_dir(trained, v, s) for s in trained.debias.seeds}
    sha = check_runs(runs, "test_random", "valid_random")[1]["none"]
    assert sha is not None
    f = runs["none", 42] / "result.json"
    r = json.loads(f.read_text(encoding="utf-8"))
    r["metrics"]["valid_random"]["git_sha"] = "old0000"
    write_json(r, f)
    with pytest.raises(ValueError, match="none.*训练"):
        check_runs(runs, "test_random", "valid_random")


@pytest.mark.parametrize("group", ["none", "pre"])
def test_mixed_training_commits_stop_before_testing(trained, pipe, monkeypatch, group):
    """测试集只跑一次：训练提交不一致要在预测之前发现。微调从 pre 开始，pre 也要检查"""
    _set_metric(trained, Variant(group, "-"), "valid_random", git_sha="old0000")
    f = debias_run_dir(trained, Variant(group, "-"), 42) / "result.json"
    r = json.loads(f.read_text(encoding="utf-8"))
    r["metrics"]["valid_random"]["git_sha"] = "new0000"
    write_json(r, f)
    monkeypatch.setattr(debias, "predict_split", lambda *a: pytest.fail("不应开始预测"))
    with pytest.raises(ValueError, match=f"{group}.*提交"):
        test_debias(trained, pipe)


def test_targets_can_be_reduced(dcfg, pipe, spy):
    dcfg.debias.targets = ["long_view"]
    train_debias(dcfg, pipe)
    assert {c["net"] for c in spy} == {"ckpt_long_view"}
