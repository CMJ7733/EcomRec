"""热门与带时间衰减的 ItemCF。不导入 torch"""
from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date

import numpy as np
import polars as pl
import scipy.sparse as sp
from omegaconf import DictConfig

from feedrec.eval.m4_runs import recall_run_dir
from feedrec.eval.recall_metrics import summarize
from feedrec.eval.results import is_done, save_predictions, save_run
from feedrec.recall.data import Corpus, check_recs, day_number
from feedrec.utils.io import write_json
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

_USER_CHUNK = 100
_SCHEMA = {"user_id": pl.Int64, "date": pl.Date, "item": pl.Int64, "rank": pl.Int64}


def _by_day(corpus: Corpus) -> Iterator[tuple[date, np.ndarray]]:
    for (d,), rows in corpus.queries.group_by("date", maintain_order=True):
        yield d, rows["user_id"].to_numpy()


def _rows(user: int, d: date, items: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"user_id": user, "date": d, "item": items, "rank": np.arange(1, items.size + 1)}, schema=_SCHEMA)


def _collect(frames: list[pl.DataFrame]) -> pl.DataFrame:
    return pl.concat([pl.DataFrame(schema=_SCHEMA), *frames]).sort("user_id", "date", "rank")


def popular(corpus: Corpus, k: int, days: int) -> pl.DataFrame:
    """前 days 天内长播用户数最多的视频，同数时依次按长播次数、物品编号"""
    out = []
    for d, users in _by_day(corpus):
        day = day_number(d)
        ranked = corpus.positives.filter(pl.col("day").is_between(day - days, day - 1)).group_by("item").agg(
            users=pl.col("user_id").n_unique(), n=pl.len(),
        ).sort("users", "n", "item", descending=[True, True, False])["item"].to_numpy()
        for user in users:
            blocked = corpus.blocked(user, day)
            head = ranked[:k + blocked.size]  # 最多去掉 blocked.size 个，剩下的一定够 k 个
            out.append(_rows(user, d, head[~np.isin(head, blocked)][:k]))
    return _collect(out)


def itemcf(corpus: Corpus, k: int, decay: float) -> pl.DataFrame:
    """物品相似度为衰减后的共同长播余弦。

    W 为（用户 × 物品），元素为 decay ** (查询日 - 最近一次长播日)，C 为按列归一化的 W，相似度 S = CᵀC。
    得分 W S = (W Cᵀ) C，只需要（用户 × 用户）的中间矩阵，不必物化 S。得分为 0 的不推荐，因此可能不足 k 个。
    """
    out = []
    for d, queries in _by_day(corpus):
        day = day_number(d)
        past = corpus.positives.filter(pl.col("day") < day).group_by("user_id", "item").agg(
            pl.col("day").max()).sort("user_id", "item")
        if past.height == 0:
            continue
        users, row = np.unique(past["user_id"].to_numpy(), return_inverse=True)
        items, col = np.unique(past["item"].to_numpy(), return_inverse=True)
        w = sp.csr_matrix((decay ** (day - past["day"].to_numpy()).astype(np.float64), (row, col)), (users.size, items.size))
        c = (w @ sp.diags(1 / np.sqrt(np.asarray(w.multiply(w).sum(0)).ravel()))).tocsr()
        mixed = (w @ c.T).toarray()
        known = np.intersect1d(queries, users)
        for start in range(0, known.size, _USER_CHUNK):
            chunk = known[start:start + _USER_CHUNK]
            for user, score in zip(chunk, np.asarray(mixed[np.searchsorted(users, chunk)] @ c)):
                blocked = corpus.blocked(user, day)
                at = np.minimum(np.searchsorted(items, blocked), items.size - 1)
                score[at[items[at] == blocked]] = 0
                score = np.round(score, 9)  # 去掉浮点末位差异，并列时按编号
                # 先取前 k 名的分数线，并列的全部留下再排序，结果不依赖 argpartition 的顺序
                line = np.partition(score, -k)[-k] if score.size > k else 0
                top = np.flatnonzero((score >= line) & (score > 0))
                out.append(_rows(user, d, items[top[np.argsort(-score[top], kind="stable")][:k]]))
    return _collect(out)


def _choose_decay(cfg: DictConfig, corpus: Corpus, k: int) -> dict:
    scores = [{"decay": decay, "recall": summarize(itemcf(corpus, k, decay), corpus.truth, corpus.library.height, [k])[f"recall@{k}"]}
              for decay in cfg.recall.itemcf_decays]
    return {"decay": max(scores, key=lambda s: s["recall"])["decay"], "scores": scores}


def run_baseline(cfg: DictConfig, corpus: Corpus, model: str, stage: str) -> None:
    """stage 为 valid 或 test，corpus 须为同一切分"""
    path, k = recall_run_dir(cfg, model, 0), max(cfg.recall.ks)
    if is_done(path, stage):
        log.info(f"已完成，跳过：{path.name} {stage}")
        return
    if stage == "test" and not is_done(path, "valid"):
        raise FileNotFoundError(f"{path.name} 还没有验证结果，请先运行 stage=valid")
    if model == "pop":
        recs = popular(corpus, k, cfg.recall.popular_days)
    else:
        if stage == "valid":
            write_json(_choose_decay(cfg, corpus, k), path / "params.json")
        params = json.loads((path / "params.json").read_text(encoding="utf-8"))
        recs = itemcf(corpus, k, params["decay"])
    write_recs(cfg, corpus, model, 0, stage, recs)


def write_recs(cfg: DictConfig, corpus: Corpus, model: str, seed: int, stage: str, recs: pl.DataFrame) -> None:
    """核对后保存推荐结果与汇总指标"""
    check_recs(recs, corpus)
    path = recall_run_dir(cfg, model, seed)
    save_predictions(path, stage, recs)
    metrics = summarize(recs, corpus.truth, corpus.library.height, list(cfg.recall.ks))
    save_run(cfg, path, {"model": model, "target": "recall", "seed": seed}, stage, metrics)
    log.info(f"{path.name} {stage}：" + " ".join(f"{name}={v:.4f}" for name, v in metrics.items()))
