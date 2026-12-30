"""双塔召回：采样 softmax 加 logQ 纠偏，对全库精确检索。本模块不得导入 lightgbm 或 faiss"""
from __future__ import annotations

import shutil
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from omegaconf import DictConfig

from feedrec.data.split import split_bounds
from feedrec.eval.m4_runs import recall_run_dir
from feedrec.eval.recall_metrics import hit_table, recall_table
from feedrec.eval.results import is_done
from feedrec.features.pipeline import ITEM_SPARSE, FeaturePipeline
from feedrec.features.sequence import pointers
from feedrec.features.text import load_text
from feedrec.rank.trainer import TensorData, train_model
from feedrec.recall.baselines import write_recs
from feedrec.recall.data import Corpus, day_number
from feedrec.utils.device import pick_device
from feedrec.utils.io import atomic_write, read_parquet, write_json
from feedrec.utils.logger import get_logger
from feedrec.utils.seed import set_seed

log = get_logger(__name__)

NET_FILE = "net.pt"
_HISTORY_COLUMNS = [ITEM_SPARSE.index(c) for c in ("video_id", "author_id", "cat1")]
_ENCODE_CHUNK = 65536


# ---- 采样 softmax ----


def known_positives(
    user: torch.Tensor, cand: torch.Tensor, pos_user: torch.Tensor, pos_item: torch.Tensor, n_users: int, n_items: int,
) -> torch.Tensor:
    """（批，候选数）的布尔矩阵：候选是否为该行用户的训练期正例。pos_user 与 pos_item 为全部训练期正例"""
    items, inverse = cand.unique(return_inverse=True)
    column = torch.full((n_items,), -1, device=cand.device)
    column[items] = torch.arange(items.numel(), device=cand.device)
    at = column[pos_item]
    hit = at >= 0
    table = torch.zeros(n_users, items.numel(), dtype=torch.bool, device=cand.device)
    table[pos_user[hit], at[hit]] = True
    return table[user][:, inverse]


def log_sampling_prob(positives: np.ndarray, pool: np.ndarray, n_items: int, batch: int, uniform: int) -> torch.Tensor:
    """混合采样下每个物品被抽为候选的对数概率：批内按正样本频次，其余在 pool 内均匀"""
    q = np.bincount(positives, minlength=n_items) / positives.size * batch / (batch + uniform)
    q[pool] += uniform / (batch + uniform) / pool.size
    return torch.tensor(np.log(np.maximum(q, 1e-12)), dtype=torch.float32)  # 不会被抽到的物品取下限


def sampled_logits(
    u: torch.Tensor, v: torch.Tensor, known: torch.Tensor, log_q: torch.Tensor, tau: float,
) -> torch.Tensor:
    """（B，B+M）的 logits，第 i 行的正样本在第 i 列；该用户的其他已知正例被屏蔽"""
    diagonal = torch.eye(*known.shape, dtype=torch.bool, device=known.device)
    with torch.autocast(u.device.type, enabled=False):  # 除以温度会放大半精度的舍入误差
        logits = u.float() @ v.float().T / tau - log_q
    return logits.masked_fill(known & ~diagonal, -torch.inf)


# ---- 网络 ----


class TwoTower(nn.Module):
    """训练时 sparse 的列为：用户、历史起点、历史终点、正样本、困难负样本（-1 为没有）"""

    def __init__(self, cfg: DictConfig, n_users: int, vocab_sizes: list[int], text_dim: int) -> None:
        super().__init__()
        c, dim = cfg, cfg.embedding_dim
        self.tau, self.n_history, self.n_uniform = c.temperature, c.history, c.n_uniform
        self.hard_weight = 0.0
        self.register_buffer("offsets", torch.tensor([0, *vocab_sizes[:-1]]).cumsum(0), persistent=False)
        self.items = nn.Embedding(sum(vocab_sizes), dim)
        self.users = nn.Embedding(n_users + 1, dim)
        for table in (self.items, self.users):
            nn.init.normal_(table.weight, std=0.01)
        self.item_tower = self._tower(len(vocab_sizes) * dim + 1 + text_dim, c)
        self.user_tower = self._tower((1 + len(_HISTORY_COLUMNS)) * dim, c)

    @staticmethod
    def _tower(in_dim: int, c: DictConfig) -> nn.Sequential:
        """不用 BatchNorm：同批的正样本互为负样本，批统计会泄露谁和谁配对"""
        layers: list[nn.Module] = []
        for h in c.hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        return nn.Sequential(*layers, nn.Linear(in_dim, c.dim))

    def _put(self, **buffers: torch.Tensor) -> None:
        for name, value in buffers.items():
            self.register_buffer(name, value.to(self.items.weight.device), persistent=False)  # 不进检查点

    def set_library(self, library: pl.DataFrame, text: np.ndarray | None) -> None:
        self._put(item_sparse=torch.tensor(library.select(f"{c}_idx" for c in ITEM_SPARSE).to_numpy(), dtype=torch.int32),
                  item_dense=torch.tensor(library.select("log_duration").to_numpy(), dtype=torch.float32),
                  item_text=torch.tensor(np.zeros((library.height, 0), np.float16) if text is None else text))

    def set_history(self, positives: pl.DataFrame) -> None:
        self._put(history_item=torch.tensor(positives["item"].to_numpy(), dtype=torch.int64))

    def set_training(self, pos_user: np.ndarray, pos_item: np.ndarray, pool: np.ndarray, log_q: torch.Tensor) -> None:
        self._put(pos_user=torch.tensor(pos_user), pos_item=torch.tensor(pos_item), pool=torch.tensor(pool), log_q=log_q)

    def _embed(self, items: torch.Tensor, columns: list[int]) -> torch.Tensor:
        """编号 0 表示未知，向量恒为 0"""
        idx = self.item_sparse[items][..., columns].long()
        return (self.items(idx + self.offsets[columns]) * (idx > 0).unsqueeze(-1)).flatten(-2)

    def encode_item(self, items: torch.Tensor) -> torch.Tensor:
        x = [self._embed(items, list(range(len(ITEM_SPARSE)))), self.item_dense[items], self.item_text[items].float()]
        return F.normalize(self.item_tower(torch.cat(x, dim=1)), dim=1)

    def encode_user(self, rows: torch.Tensor) -> torch.Tensor:
        """rows 的前三列为用户编号（0 为未知）、历史起点、历史终点"""
        user, start, end = rows[:, :3].unbind(1)
        pos = end[:, None] - 1 - torch.arange(self.n_history, device=rows.device)
        ok = (pos >= start[:, None]).unsqueeze(-1)
        event = self._embed(self.history_item[pos.clamp(min=0)], _HISTORY_COLUMNS) * ok
        mean = event.sum(1) / ok.sum(1).clamp(min=1)  # 没有历史时为 0
        emb = self.users(user) * (user > 0).unsqueeze(-1)
        return F.normalize(self.user_tower(torch.cat([emb, mean], dim=1)), dim=1)

    def forward(self, dense: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
        """返回每行的损失"""
        user, positive, hard = sparse[:, 0], sparse[:, 3], sparse[:, 4]
        # 在 CPU 上抽样：检查点保存了 CPU 的随机状态，续训与一次训完的结果相同
        drawn = self.pool[torch.randint(self.pool.numel(), (self.n_uniform,)).to(sparse.device)]
        cand = torch.cat([positive, drawn])
        known = known_positives(user, cand, self.pos_user, self.pos_item, self.users.num_embeddings, self.log_q.numel())
        u, v = self.encode_user(sparse), self.encode_item(cand)
        logits = sampled_logits(u, v, known, self.log_q[cand], self.tau)
        loss = F.cross_entropy(logits, torch.arange(user.numel(), device=user.device), reduction="none")
        if self.hard_weight:
            s_hard = (u.float() * self.encode_item(hard.clamp(min=0)).float()).sum(1)
            s_pos = (u.float() * v[:user.numel()].float()).sum(1)
            loss = loss + self.hard_weight * F.softplus((s_hard - s_pos) / self.tau) * (hard >= 0)
        return loss


# ---- 检索 ----


@torch.no_grad()
def recommend(user_vec: torch.Tensor, item_vec: torch.Tensor, corpus: Corpus, k: int, chunk: int = 64) -> pl.DataFrame:
    """对全库精确计算内积，去掉已看过和当天不可用的视频后取前 k 个。user_vec 与 corpus.queries 逐行对应"""
    device, q = item_vec.device, corpus.queries
    avail = torch.tensor(corpus.avail_day, device=device)
    users, days = q["user_id"].to_numpy(), np.array([day_number(d) for d in q["date"]], dtype=np.int64)
    out = []
    for lo in range(0, q.height, chunk):
        score = user_vec[lo:lo + chunk] @ item_vec.T
        day = torch.tensor(days[lo:lo + chunk], device=device)
        score.masked_fill_(avail > day[:, None], -torch.inf)
        blocked = [corpus.blocked(u, d) for u, d in zip(users[lo:lo + chunk], days[lo:lo + chunk])]
        row = np.repeat(np.arange(len(blocked)), [b.size for b in blocked])
        score[torch.tensor(row, device=device), torch.tensor(np.concatenate(blocked), device=device)] = -torch.inf
        value, item = score.topk(min(k, score.shape[1]), dim=1)
        keep = value.isfinite().cpu().numpy()
        at, rank = np.nonzero(keep)
        out.append(pl.DataFrame({"row": lo + at, "item": item.cpu().numpy()[keep], "rank": rank + 1}))
    recs = pl.concat(out)
    return q[recs["row"]].hstack(recs.select("item", pl.col("rank").cast(pl.Int64)))


# ---- 数据 ----


class RecallData:
    """双塔的训练与评估数据。split 为评估切分"""

    def __init__(self, cfg: DictConfig, pipe: FeaturePipeline, split: str, corpus: Corpus | None = None) -> None:
        self.cfg, self.pipe, self.corpus = cfg, pipe, corpus or Corpus.build(cfg, pipe, split)
        lo, hi = split_bounds(cfg, "train")
        self._lo, self._hi = day_number(lo), day_number(hi)

    @cached_property
    def past(self) -> pl.DataFrame:
        """训练期末及以前的全部长播"""
        return self.corpus.positives.filter(pl.col("day") <= self._hi)

    @cached_property
    def users(self) -> np.ndarray:
        return self.past["user_id"].unique().sort().to_numpy()

    @cached_property
    def pool(self) -> np.ndarray:
        """均匀负样本只从训练期末已可用的视频中抽，否则模型会学到「没在训练期出现过的都是负的」"""
        return np.flatnonzero(self.corpus.avail_day <= self._hi)

    def _user_index(self, user_id: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(self.users, user_id), self.users.size - 1)
        return np.where(self.users[at] == user_id, at + 1, 0)

    def _user_rows(self, positives: pl.DataFrame, rows: pl.DataFrame) -> np.ndarray:
        """rows 含 user_id 与 date → 用户编号、历史起点、历史终点（截止到前一天）"""
        ptr = pointers(positives.with_columns(known_ms="time_ms"), rows.with_columns(time_ms=pl.lit(positives["time_ms"].min())))
        return np.stack([self._user_index(rows["user_id"].to_numpy()), ptr["seq_start"].to_numpy(), ptr["seq_end"].to_numpy()], 1)

    def query_rows(self, corpus: Corpus | None = None) -> torch.Tensor:
        corpus = corpus or self.corpus
        return torch.tensor(self._user_rows(corpus.positives, corpus.queries))

    @cached_property
    def _shown(self) -> pl.DataFrame:
        """训练期「曝光未长播」的（用户，天，物品），去掉该用户长播过的"""
        rows = read_parquet(Path(self.cfg.work_dir) / "interim" / "log.parquet").filter(
            (pl.col("is_rand") == 0) & (pl.col("long_view") == 0)
            & pl.col("date").is_between(*split_bounds(self.cfg, "train")))
        return rows.join(self.corpus.library.select("video_id", hard="item"), on="video_id").select(
            "user_id", pl.col("date").to_physical().cast(pl.Int64).alias("day"), "hard",
        ).unique().join(self.past.select("user_id", hard="item"), on=["user_id", "hard"], how="anti").sort(
            "user_id", "day", "hard")

    def train_rows(self, seed: int) -> pl.DataFrame:
        """每条训练期长播一行：user_id, day, item, hard（同一用户同一天随机一条曝光未长播，没有则为 -1）"""
        rows = self.past.filter(pl.col("day") >= self._lo).select("user_id", "day", "item")
        groups = self._shown.with_row_index("_row").group_by("user_id", "day").agg(
            first=pl.col("_row").min().cast(pl.Int64), n=pl.len().cast(pl.Int64))
        draw = pl.Series("_u", np.random.default_rng(seed).random(rows.height))
        rows = rows.with_columns(draw).join(groups, on=["user_id", "day"], how="left", maintain_order="left").with_columns(
            _at=pl.col("first") + (pl.col("_u") * pl.col("n")).floor().cast(pl.Int64))
        return rows.select("user_id", "day", "item",
                           hard=self._shown["hard"].gather(rows["_at"]).fill_null(-1).cast(pl.Int64))

    def train_tensors(self, seed: int) -> TensorData:
        rows = self.train_rows(seed)
        state = self._user_rows(self.corpus.positives, rows.with_columns(date=pl.col("day").cast(pl.Int32).cast(pl.Date)))
        return self._tensor_data(torch.tensor(np.concatenate([state, rows.select("item", "hard").to_numpy()], 1)))

    @staticmethod
    def _tensor_data(sparse: torch.Tensor) -> TensorData:
        """双塔不用稠密特征和标签，占位以复用 train_model"""
        n, device = sparse.shape[0], pick_device()
        return TensorData(torch.zeros(n, 0, device=device), sparse.to(device), torch.zeros(n, device=device), np.empty(0), np.empty(0))

    def net(self, model: str) -> TwoTower:
        c, library = self.cfg.recall.two_tower, self.corpus.library
        text = load_text(self.cfg) if model == "tt_text" else None
        net = TwoTower(c, self.users.size, [self.pipe.vocab_sizes[f"{x}_idx"] for x in ITEM_SPARSE],
                       0 if text is None else text.shape[1])
        net.set_library(library, text)
        net.set_history(self.corpus.positives)
        train = self.past.filter(pl.col("day") >= self._lo)["item"].to_numpy()
        net.set_training(self._user_index(self.past["user_id"].to_numpy()), self.past["item"].to_numpy(), self.pool,
                         c.logq * log_sampling_prob(train, self.pool, library.height, c.batch_size, c.n_uniform))
        net.hard_weight = c.hard_weight if model == "tt_hard" else 0.0
        return net


# ---- 训练与测试 ----


@torch.no_grad()
def encode(net: TwoTower, data: RecallData) -> tuple[torch.Tensor, torch.Tensor]:
    """（查询向量，全库物品向量）"""
    net.eval()
    device = net.items.weight.device
    items = torch.arange(data.corpus.library.height, device=device)
    return (net.encode_user(data.query_rows().to(device)),
            torch.cat([net.encode_item(chunk) for chunk in items.split(_ENCODE_CHUNK)]))


def valid_recall(net: TwoTower, data: RecallData, k: int) -> float:
    recs = recommend(*encode(net, data), data.corpus, k)
    return float(recall_table(hit_table(recs, data.corpus.truth), k)["auc"].mean())


_VECTOR_FILES = ("query_vec.npy", "item_vec.npy")


def _save_vectors(path: Path, queries: torch.Tensor, items: torch.Tensor) -> None:
    """供 14_ann.py 使用，该脚本不能导入 torch"""
    for name, vec in zip(_VECTOR_FILES, (queries, items)):
        def write(tmp: Path, vec: torch.Tensor = vec) -> None:
            with open(tmp, "wb") as f:
                np.save(f, vec.cpu().numpy().astype(np.float16))

        atomic_write(path / name, write)


def run_two_tower(data: RecallData, model: str, seed: int, stage: str) -> None:
    """stage 为 valid 或 test，须与 data 的评估切分相同"""
    cfg, c = data.cfg, data.cfg.recall.two_tower
    path, k = recall_run_dir(cfg, model, seed), max(cfg.recall.ks)
    keep_vectors = stage == "test" and model == "tt" and seed == cfg.seeds[0]
    if stage == "valid":  # 模型文件丢失（例如 Drive 未同步完）且还没测试过，需要重训
        usable = (path / NET_FILE).exists() or is_done(path, "test")
    else:
        usable = not keep_vectors or all((path / f).exists() for f in _VECTOR_FILES)
    if is_done(path, stage) and usable:
        log.info(f"已完成，跳过：{path.name} {stage}")
        return
    path.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    net = data.net(model)
    if stage == "valid":
        log.info(f"训练 {model} s{seed}")
        train = data.train_tensors(seed)
        history = train_model(net, train, train, c, path / "ckpt", seed, loss_fn=lambda out, y: out.mean(),
                              score_fn=lambda m, _valid, _batch: valid_recall(m, data, k))
        write_json(history, path / "history.json")
        atomic_write(path / NET_FILE, lambda p: torch.save(net.state_dict(), p))
    else:
        if not (path / NET_FILE).exists():
            raise FileNotFoundError(f"{path / NET_FILE} 不存在，请先运行 stage=valid")
        net.load_state_dict(torch.load(path / NET_FILE, map_location="cpu", weights_only=True))
        net.to(pick_device())
    queries, items = encode(net, data)
    if keep_vectors:
        _save_vectors(path, queries, items)
    write_recs(cfg, data.corpus, model, seed, stage, recommend(queries, items, data.corpus, k))
    shutil.rmtree(path / "ckpt", ignore_errors=True)  # 结果写完才删，在此之前断开可从检查点恢复
