"""M3 报告：用随机生成的预测文件检查，不训练"""
from __future__ import annotations

import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from test_report_m2 import _joint
from test_report_m2 import m2 as m2  # noqa: PLC0414  夹具：M2 全部运行与 M1 DeepFM

from feedrec.eval.bootstrap import CI
from feedrec.eval.debias_runs import (
    PRE,
    TESTED_GROUPS,
    debias_run_dir,
    replay_file,
    select_variants,
    variants,
)
from feedrec.eval.rank_metrics import gauc, user_day_auc
from feedrec.eval.report_m3 import collect_m3, main_verdict, plot_ranks, render_m3, verdict
from feedrec.eval.results import (
    evaluate,
    load_predictions,
    net_run_dir,
    run_dir,
    save_predictions,
    save_run,
)
from feedrec.features.debias import debias_dir, density_key
from feedrec.utils.io import write_json, write_parquet

UP, DOWN, WIDE = CI(.004, .002, .006), CI(-.004, -.006, -.002), CI(.001, -.001, .003)
POS, NEG, MIXED = [.01, .002, .003, .004, .001], [-.01, -.002, -.003, -.004, -.001], [.02, -.001, .003, .004, .001]
STATES = {"有效": (UP, POS), "更差": (DOWN, NEG), "不稳定，不下结论": (UP, MIXED), "无显著差异": (WIDE, POS)}


# ---- 判定规则 ----


@pytest.mark.parametrize("ci, seeds, want", [
    (UP, POS, "有效"), (UP, MIXED, "不稳定，不下结论"), (WIDE, POS, "无显著差异"), (DOWN, NEG, "更差"),
    (DOWN, MIXED, "不稳定，不下结论"), (CI(*[float("nan")] * 3), POS, "无法计算"), (UP, [.1, .2], "有效")])
def test_verdict(ci, seeds, want):
    assert verdict(ci, seeds) == want


def test_zero_seed_diff_is_not_same_sign():
    assert verdict(UP, [.01, 0.0, .003]) == "不稳定，不下结论"


def test_all_sixteen_combinations():
    """只有胜过 none 之后，与 ft_std 的差值才影响主结论"""
    after_gain = {"有效": "有效", "不稳定，不下结论": "不稳定，不下结论"}
    for (a, vs_none), (b, vs_control) in product(STATES.items(), STATES.items()):
        want = after_gain.get(b, "收益来自再训练，不来自随机流量") if a == "有效" else a
        assert main_verdict(vs_none, vs_control) == want.replace("无显著差异", "相对不纠偏无显著差异"), (a, b)


# ---- 报告 ----

NOISE = {"none": 2.0, "weight": 1.9, "pre": 2.5, "ft_rand": 0.6, "ft_std": 2.0}
SPLITS = {"valid_random": "valid", "test_biased": "test_biased", "test_random": "test_random"}


def _pred(cfg, group, seed, split):
    """标签与 M2 夹具相同，噪声决定好坏"""
    base = _joint("ple", 0, SPLITS[split])
    rng = np.random.default_rng([seed, list(NOISE).index(group)])
    noise = rng.normal(0, NOISE[group], base.height)
    keep = ["user_id", "date", "tab", "duration_ms", *cfg.debias.targets]
    def noisy(t):
        x = np.log(base[f"p_{t}"] / (1 - base[f"p_{t}"])).to_numpy() + noise
        return pl.Series(f"p_{t}", 1 / (1 + np.exp(-x)))
    return base.select(keep).with_columns(noisy(t) for t in cfg.debias.targets)


def _metrics(pred, targets):
    out = {}
    for t in targets:
        rows = pred.filter(pl.col(t).is_not_null()).select("user_id", "date", y=t, score=f"p_{t}")
        out |= {f"{t}/{k}": v for k, v in evaluate(rows).items()}
    return out


def _replay(group, seed):
    rng = np.random.default_rng(5)
    n = 4000
    df = pl.DataFrame({"user_id": np.arange(n) % 200, "video_id": rng.integers(0, 300, n), "date": 0,
                       "long_view": rng.integers(0, 2, n)})
    rank = np.random.default_rng([seed, list(NOISE).index(group)]).integers(1, 301, n)
    return df.with_columns(rank=pl.Series(rank))


def _write_m3(cfg):
    for v in variants(cfg):
        for s in cfg.debias.seeds:
            d = debias_run_dir(cfg, v, s)
            for split in SPLITS if v.group != "pre" else ["valid_random"]:
                pred = _pred(cfg, v.group, s, split)
                save_predictions(d, split, pred)
                save_run(cfg, d, {"seed": s}, split, _metrics(pred, cfg.debias.targets))
            write_json({t: {"train_loss": [.5, .4], "valid_score": [.5, .6]} for t in cfg.debias.targets}, d / "history.json")
            write_parquet(_replay(v.group, s), replay_file(cfg, d))


@pytest.fixture
def m3(m2):
    cfg, rng = m2.cfg, np.random.default_rng(3)
    for s in cfg.seeds:
        for split in ("valid", "test_biased", "test_random"):
            for m, src in (("popularity", "wt"), ("lgb", "mmoe")):
                for t in cfg.targets:
                    p = _joint("mmoe", s, split).select("user_id", "date", y=t, score=f"p_{t}")
                    if src == "wt":
                        p = p.with_columns(score=pl.Series(rng.random(p.height)))
                    d = run_dir(cfg, m, t, s)
                    save_predictions(d, split, p)
                    save_run(cfg, d, {"model": m}, split, evaluate(p))
    out = debias_dir(cfg)
    write_json({"main": "build0", "days": list(cfg.debias.days), "build_id": "rand0"}, out / "manifest.json")
    write_parquet(pl.DataFrame({"weight": rng.lognormal(0, 1, 1000)}), out / "weights.parquet")
    write_json({"key": density_key(cfg), "auc": 0.77, "n_std": 400, "n_rand": 1000}, out / "density.json")
    n = 6000
    late = rng.random(n) < 0.5
    write_parquet(pl.DataFrame({"video_id": rng.integers(0, 300, n), "is_rand": late.astype(int), "duration_ms": 1000,
                                "date": np.where(late, np.datetime64("2022-05-01"), np.datetime64("2022-04-15"))}),
                  f"{cfg.work_dir}/interim/log.parquet")
    _write_m3(cfg)
    return SimpleNamespace(cfg=cfg)


def _edit(path, fn):
    r = json.loads(path.read_text(encoding="utf-8"))
    fn(r)
    write_json(r, path)


def test_report_has_all_sections(m3):
    r = collect_m3(m3.cfg)
    md = render_m3(r)
    for text in ("名次对比", "纠偏", "概率质量", "回放", "结论", "次要", "popularity", "mmoe_tab", *TESTED_GROUPS, "Top-10",
                 "Top-50", "0.77", "rand0", "abc1234", "2/2", "多重比较"):
        assert text in md, text
    assert r["conclusion"]["main"] == "有效"


def test_report_has_no_nan(m3):
    md = render_m3(collect_m3(m3.cfg))
    assert "nan" not in md and "None" not in md


def test_report_is_json_serialisable(m3):
    json.dumps(collect_m3(m3.cfg), allow_nan=False)


def test_gauc_matches_direct_computation(m3):
    rows = collect_m3(m3.cfg)["splits"]["test_random"]["groups"]["is_skip"]
    row = next(x for x in rows if x["group"] == "ft_std")
    v = select_variants(m3.cfg)["ft_std"]
    want = []
    for s in m3.cfg.debias.seeds:
        p = load_predictions(debias_run_dir(m3.cfg, v, s), "test_random").filter(pl.col("is_skip").is_not_null())
        want.append(gauc(user_day_auc(*(p[c].to_numpy() for c in ("is_skip", "p_is_skip", "user_id", "date")))))
    assert row["gauc"].mean == pytest.approx(np.mean(want))


def test_control_diff_is_rand_minus_std(m3):
    data = collect_m3(m3.cfg)["splits"]["test_random"]
    by = {x["group"]: x["gauc"].mean for x in data["groups"]["long_view"]}
    assert data["control"]["long_view"]["diff"].mean == pytest.approx(by["ft_rand"] - by["ft_std"])


def test_conclusion_uses_random_long_view_only(m3):
    """把点击、秒滑和普通流量的预测打乱，主结论不变；打乱随机流量长播则改变"""
    def shuffle(split, targets):
        for s in m3.cfg.debias.seeds:
            d = debias_run_dir(m3.cfg, select_variants(m3.cfg)["ft_rand"], s)
            p = load_predictions(d, split)
            rnd = np.random.default_rng(s).random(p.height)
            save_predictions(d, split, p.with_columns(pl.Series(f"p_{t}", rnd) for t in targets))

    shuffle("test_random", ["is_click", "is_skip"])
    shuffle("test_biased", ["is_click", "long_view", "is_skip"])
    assert collect_m3(m3.cfg)["conclusion"]["main"] == "有效"
    shuffle("test_random", ["long_view"])
    assert collect_m3(m3.cfg)["conclusion"]["main"] == "更差"


def test_weight_verdict_is_marked_secondary(m3):
    line = next(x for x in render_m3(collect_m3(m3.cfg)).splitlines() if x.startswith("- ") and "`weight" in x)
    assert "次要" in line


def test_sample_share_is_noted_when_not_effective(m3):
    r = collect_m3(m3.cfg)
    note = "不能外推"
    assert note not in render_m3(r)
    r["conclusion"]["main"] = "相对不纠偏无显著差异"
    assert "40%" in next(x for x in render_m3(r).splitlines() if note in x)
    r["meta"]["random_share"] = 1.0  # 全部用上时没有外推问题
    assert note not in render_m3(r)


def test_groups_without_parameters_have_plain_names(m3):
    assert "none--" not in render_m3(collect_m3(m3.cfg))


def test_unstable_neighbours_are_tied_but_keep_ranks(m3):
    """lgb 与 deepfm、mmoe 的预测完全相同：差值为 0，标并列，名次仍各不相同"""
    for rows in collect_m3(m3.cfg)["splits"]["test_random"]["ranks"].values():
        assert [x["rank"] for x in rows] == list(range(1, 8))
        assert [x["gauc"].mean for x in rows] == sorted((x["gauc"].mean for x in rows), reverse=True)
        assert rows[0]["diff"] is None and not rows[0]["tied"]
        same = [x["model"] in ("lgb", "deepfm", "mmoe") for x in rows]
        first = same.index(True)
        assert same[first:first + 3] == [True] * 3
        assert rows[first + 1]["tied"] and rows[first + 2]["tied"]
        assert rows[-1]["model"] == "popularity" and not rows[-1]["tied"]


def test_milestones_may_come_from_different_commits(m3):
    """M1、M2、M3 的提交号互不相同是正常的，同一里程碑内不同才报错"""
    def set_sha(path, sha, splits=("test_biased", "test_random")):
        _edit(path / "result.json", lambda r: [r["metrics"][s].update(git_sha=sha) for s in splits])

    cfg = m3.cfg
    for m, t, s in product(("popularity", "lgb", "deepfm"), cfg.targets, cfg.seeds):
        set_sha(run_dir(cfg, m, t, s), "m1test")
    assert collect_m3(cfg)["meta"]["test_sha"] == {"M1": "m1test", "M2": "abc1234", "M3": "abc1234"}
    set_sha(debias_run_dir(cfg, select_variants(cfg)["none"], 42), "other00")
    with pytest.raises(ValueError, match="提交"):
        collect_m3(cfg)


def test_split_commits_must_agree(m3):
    cfg = m3.cfg
    for v, s in product(select_variants(cfg).values(), cfg.debias.seeds):
        _edit(debias_run_dir(cfg, v, s) / "result.json", lambda r: r["metrics"]["test_biased"].update(git_sha="other00"))
    with pytest.raises(ValueError, match="M3.*提交"):
        collect_m3(cfg)


def test_base_commits_are_checked_and_shown(m3):
    """微调从 pre 的权重开始，底座混用提交时主结论不可信"""
    assert "pre `abc1234`" in render_m3(collect_m3(m3.cfg))
    _edit(debias_run_dir(m3.cfg, PRE, 42) / "result.json", lambda r: r["metrics"]["valid_random"].update(git_sha="other00"))
    with pytest.raises(ValueError, match="pre.*提交"):
        collect_m3(m3.cfg)


def test_missing_runs_are_listed(m3):
    cfg = m3.cfg
    d = debias_run_dir(cfg, select_variants(cfg)["ft_std"], 2026)
    replay_file(cfg, d).unlink()
    with pytest.raises(FileNotFoundError, match=d.name):
        collect_m3(cfg)
    (run_dir(cfg, "lgb", "long_view", 42) / "result.json").unlink()
    with pytest.raises(FileNotFoundError, match="lgb-long_view-s42"):
        collect_m3(cfg)


def test_reference_uses_common_seeds_only(m3):
    """M3 的种子比 M2 多：原单塔只与同种子的 none 比较"""
    m3.cfg.debias.seeds = [42, 7]
    _write_m3(m3.cfg)
    r = collect_m3(m3.cfg)
    ref = r["splits"]["test_random"]["reference"]["long_view"]
    assert r["meta"]["reference_seeds"] == [42]

    def g(path):
        p = load_predictions(path, "test_random")
        return gauc(user_day_auc(*(p[c].to_numpy() for c in ("long_view", "p_long_view", "user_id", "date"))))

    want = g(net_run_dir(m3.cfg, "single", 42)) - g(debias_run_dir(m3.cfg, select_variants(m3.cfg)["none"], 42))
    assert ref["diff"].mean == pytest.approx(want)


def test_finetune_change_from_base_is_reported(m3):
    """微调在验证段比底座差时要能看出来"""
    cfg = m3.cfg
    for s in cfg.debias.seeds:
        _edit(debias_run_dir(cfg, PRE, s) / "result.json",
              lambda r: r["metrics"]["valid_random"].update({"long_view/gauc": 0.99}))
    delta = collect_m3(cfg)["meta"]["vs_pre"]
    assert set(delta) == {"ft_rand", "ft_std"} and all(d["long_view"] < 0 for d in delta.values())


def test_unfinished_finetuning_is_noted(m3):
    """最优轮是允许的最后一轮（smoke 为 2 轮）时注明"""
    cfg, note = m3.cfg, "可能未训练充分"
    assert note in render_m3(collect_m3(cfg))
    for v, s in product(variants(cfg), cfg.debias.seeds):
        _edit(debias_run_dir(cfg, v, s) / "history.json", lambda h: [x.update(valid_score=[.6, .5]) for x in h.values()])
    assert note not in render_m3(collect_m3(cfg))


def test_uneven_exposure_is_noted(m3):
    r = collect_m3(m3.cfg)
    r["randomness"]["uniform"] = False
    assert "回放只作参考" in render_m3(r)
    r["randomness"]["uniform"] = True
    assert "回放只作参考" not in render_m3(r)


def test_plot_is_written(m3, tmp_path):
    plot_ranks(collect_m3(m3.cfg), tmp_path / "ranks.png")
    assert (tmp_path / "ranks.png").read_bytes()[:4] == b"\x89PNG"
