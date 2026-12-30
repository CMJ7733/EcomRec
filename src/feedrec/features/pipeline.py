"""离线训练与在线推理共用的特征管线"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import DictConfig, OmegaConf

from feedrec.data.schema import ONEHOT_COLUMNS, TARGETS
from feedrec.features.rolling import estimate_prior, rolling_table
from feedrec.quality.contracts import DataContractViolation
from feedrec.utils.io import read_parquet, write_json, write_parquet

# 请求时就能知道的列；transform 只依赖它们
INPUT_COLUMNS = ["user_id", "video_id", "date", "hour", "tab", "duration_ms"]

# 前缀 → (键, 目标, 是否输出曝光排名)。交叉特征只取长播率，窗口与主表相同
_ROLLING = {
    "video": (["video_id"], TARGETS, True),
    "author": (["author_id"], TARGETS, True),
    "cat1": (["cat1"], TARGETS, True),
    "user": (["user_id"], TARGETS, True),
    "user_author": (["user_id", "author_id"], ("long_view",), False),
    "user_cat1": (["user_id", "cat1"], ("long_view",), False),
}
_HASHED = ("video_id", "author_id")
_SPARSE = (
    "user_id", "video_id", "author_id", "cat1", "cat2", "first_tag", "music_type",
    "upload_type", "video_type", "tab", "hour", "duration_bucket",
)
# 只由视频决定的稀疏特征，召回的物品塔使用
ITEM_SPARSE = (
    "video_id", "author_id", "cat1", "cat2", "first_tag", "music_type", "upload_type", "video_type",
    "duration_bucket",
)
_N_DURATION_BUCKETS = 10
_UNKNOWN_AUTHOR = -1


class FeaturePipeline:
    def __init__(self, cfg: DictConfig) -> None:
        f = cfg.features
        self.windows = list(f.windows)
        self.min_freq = int(f.min_freq)
        self.hash_buckets = int(f.hash_buckets)
        self.use_user_table = bool(f.use_user_table)
        self._cfg = OmegaConf.to_container(OmegaConf.create({"features": f}))
        self.sparse = [f"{c}_idx" for c in self._sparse_raw]
        self.dense = self._rolling_columns() + ["log_duration"]
        if self.use_user_table:
            self.dense.append("log_register_days")
        self.vocab_sizes: dict[str, int] = {}
        self.scaler: dict[str, tuple[float, float]] = {}
        self._vocabs: dict[str, list] = {}
        self._priors: dict[str, dict[str, tuple[float, float]]] = {}
        self._duration_edges: list[float] = []
        self._tables: dict[str, pl.DataFrame] = {}

    @property
    def _sparse_raw(self) -> list[str]:
        return [*_SPARSE, *(ONEHOT_COLUMNS if self.use_user_table else ())]

    def _rolling_columns(self) -> list[str]:
        out = []
        for prefix, (_, targets, ranked) in _ROLLING.items():
            out += [f"{prefix}_{t}_{w}d" for w in self.windows for t in targets]
            if ranked:
                out += [f"{prefix}_imp_rank_{w}d" for w in self.windows]
        return out

    # ---- 拟合 ----

    def fit(self, past_log: pl.DataFrame, users: pl.DataFrame, videos: pl.DataFrame) -> FeaturePipeline:
        """past_log 为预热期与训练期的普通流量，须含 split 列。

        词表、时长分桶和标准化只用训练期样本；users / videos 只作静态查找表，
        其中未来才出现的视频不会进入词表。
        """
        extra = set(past_log["split"].unique()) - {"warmup", "train"}
        if extra:
            raise DataContractViolation(f"fit 不允许使用这些切分：{sorted(extra)}")
        self._users, self._videos = users, videos
        train = past_log.filter(pl.col("split") == "train")
        joined = self._join_static(train)
        self._priors = {
            prefix: {t: estimate_prior(joined, keys, t) for t in targets}
            for prefix, (keys, targets, _) in _ROLLING.items()
        }
        qs = np.linspace(0, 1, _N_DURATION_BUCKETS + 1)[1:-1]
        self._duration_edges = sorted(set(np.quantile(train["duration_ms"].to_numpy(), qs).tolist()))

        joined = self._add_duration_bucket(joined)
        for col in self._sparse_raw:
            counts = joined.filter(pl.col(col).is_not_null())[col].value_counts()
            if col in _HASHED:
                counts = counts.filter((pl.col("count") >= self.min_freq) & (pl.col(col) >= 0))
            self._vocabs[col] = counts[col].sort().to_list()
            hashed = self.hash_buckets if col in _HASHED else 0
            self.vocab_sizes[f"{col}_idx"] = len(self._vocabs[col]) + 1 + hashed

        self.update_state(past_log)
        raw = self._dense_raw(train)
        for col in self.dense:
            mean, std = raw[col].mean(), raw[col].std()
            self.scaler[col] = (mean or 0.0, std if std and std > 1e-12 else 1.0)
        return self

    def update_state(self, standard_log: pl.DataFrame) -> None:
        """用普通流量重建滚动统计；每个使用日期只看之前的日志，因此可以包含评估期"""
        if (standard_log["is_rand"] != 0).any():
            raise DataContractViolation("滚动统计不允许混入随机流量")
        joined = self._join_static(standard_log)
        for prefix, (keys, targets, ranked) in _ROLLING.items():
            t = rolling_table(joined, keys, list(targets), self.windows, self._priors[prefix], prefix)
            if not ranked:
                t = t.drop(f"{prefix}_imp_rank_{w}d" for w in self.windows)
            self._tables[prefix] = t

    # ---- 变换 ----

    def transform(self, rows: pl.DataFrame) -> pl.DataFrame:
        """保持行序，原有列原样透传，追加稠密与稀疏特征"""
        dense = self._dense_raw(rows).select(
            ((pl.col(c) - self.scaler[c][0]) / self.scaler[c][1]).fill_null(0.0).cast(pl.Float32).alias(c)
            for c in self.dense
        )
        joined = self._add_duration_bucket(self._join_static(rows))
        sparse = joined.select(self._encode(c) for c in self._sparse_raw)
        return rows.hstack(dense).hstack(sparse)

    def encode_items(self, videos: pl.DataFrame) -> pl.DataFrame:
        """videos 含 video_id 与 duration_ms；编号与 transform 完全相同，保持行序"""
        joined = self._add_duration_bucket(self._join_videos(videos))
        return joined.select(self._encode(c) for c in ITEM_SPARSE)

    def upload_dates(self) -> pl.DataFrame:
        """video_id, upload_dt。不是特征，只用来判断视频在某天是否已经存在"""
        return self._videos.select("video_id", "upload_dt")

    def vocab_len(self, col: str) -> int:
        """拥有独立编号的取值个数"""
        return len(self._vocabs[col])

    def prior(self, prefix: str, target: str) -> tuple[float, float]:
        """某类实体某目标的平滑先验（均值，强度）"""
        return self._priors[prefix][target]

    def _encode(self, col: str) -> pl.Expr:
        c = pl.col(col)
        vocab = self._vocabs[col]
        default = pl.lit(0, dtype=pl.Int64)
        if col in _HASHED:
            default = pl.when(c >= 0).then(len(vocab) + 1 + c % self.hash_buckets).otherwise(0)
        if vocab:
            expr = c.replace_strict(vocab, list(range(1, len(vocab) + 1)), default=default,
                                    return_dtype=pl.Int64)
        else:
            expr = default
        return expr.fill_null(0).cast(pl.Int32).alias(f"{col}_idx")

    def _join_videos(self, rows: pl.DataFrame) -> pl.DataFrame:
        return rows.join(self._videos, on="video_id", how="left", maintain_order="left").with_columns(
            pl.col("author_id").fill_null(_UNKNOWN_AUTHOR), pl.col("cat1", "cat2").fill_null(0))

    def _join_static(self, rows: pl.DataFrame) -> pl.DataFrame:
        out = self._join_videos(rows)
        if self.use_user_table:
            out = out.join(self._users, on="user_id", how="left", maintain_order="left")
        return out

    def _add_duration_bucket(self, df: pl.DataFrame) -> pl.DataFrame:
        bucket = np.searchsorted(self._duration_edges, df["duration_ms"].to_numpy(), side="right")
        return df.with_columns(duration_bucket=pl.Series(bucket, dtype=pl.Int64))

    def _dense_raw(self, rows: pl.DataFrame) -> pl.DataFrame:
        """未标准化的稠密特征。滚动率缺失取先验均值，排名缺失取 0"""
        if not self._tables:
            raise DataContractViolation("管线没有加载滚动统计，不能计算特征")
        df = self._join_static(rows.select(INPUT_COLUMNS))
        fills = {}
        for prefix, (keys, targets, _) in _ROLLING.items():
            df = df.join(self._tables[prefix], on=[*keys, "date"], how="left", maintain_order="left")
            fills |= {f"{prefix}_{t}_{w}d": self._priors[prefix][t][0]
                      for t in targets for w in self.windows}
        exprs = [pl.col(c).fill_null(fills.get(c, 0.0)) for c in self._rolling_columns()]
        exprs.append(pl.col("duration_ms").log1p().alias("log_duration"))
        # 不用发布天数：Pure 的视频全部上传于 4/09–4/11，它等价于日期，训练与测试取值不重叠
        if self.use_user_table:
            exprs.append(pl.col("register_days").clip(lower_bound=0).log1p().alias("log_register_days"))
        return df.select(exprs)

    # ---- 持久化 ----

    def save(self, path: Path) -> None:
        path = Path(path)
        write_parquet(self._users, path / "users.parquet")
        write_parquet(self._videos, path / "videos.parquet")
        for prefix, table in self._tables.items():
            write_parquet(table, path / f"roll_{prefix}.parquet")
        write_json({
            "cfg": self._cfg, "vocabs": self._vocabs, "vocab_sizes": self.vocab_sizes,
            "scaler": self.scaler, "priors": self._priors, "duration_edges": self._duration_edges,
        }, path / "meta.json")

    @classmethod
    def load(cls, path: Path, tables: bool = True) -> FeaturePipeline:
        """tables=False 时不读滚动统计（1K 上约 5 GB），只能编码，不能 transform"""
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        obj = cls(OmegaConf.create(meta["cfg"]))
        obj._vocabs, obj.vocab_sizes = meta["vocabs"], meta["vocab_sizes"]
        obj.scaler = {k: tuple(v) for k, v in meta["scaler"].items()}
        obj._priors, obj._duration_edges = meta["priors"], meta["duration_edges"]
        obj._users, obj._videos = read_parquet(path / "users.parquet"), read_parquet(path / "videos.parquet")
        if tables:
            obj._tables = {p: read_parquet(path / f"roll_{p}.parquet") for p in _ROLLING}
        return obj


def build_pipeline(
    cfg: DictConfig, log: pl.DataFrame, users: pl.DataFrame, videos: pl.DataFrame
) -> FeaturePipeline:
    """用预热期和训练期拟合，再把滚动统计推进到日志末尾。log 须已带切分和标签"""
    standard = log.filter(pl.col("is_rand") == 0)
    pipe = FeaturePipeline(cfg).fit(
        standard.filter(pl.col("split").is_in(["warmup", "train"])), users, videos)
    pipe.update_state(standard)
    return pipe
