"""用密度比把普通流量加权成随机流量的分布（LightGBM）。本模块不得间接导入 torch"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl
from omegaconf import DictConfig, OmegaConf

from feedrec.eval.rank_metrics import compute_auc
from feedrec.features.debias import (
    clip_weights,
    debias_dir,
    density_key,
    effective_ratio,
    finetune_days,
    load_debias,
    weights_ready,
)
from feedrec.features.pipeline import FeaturePipeline
from feedrec.features.store import feature_dir
from feedrec.rank.lgb import LGBRanker
from feedrec.utils.io import read_parquet, write_json, write_parquet
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

_EPS, _SEED = 1e-4, 42


def density_ratio(
    std: pl.DataFrame, rand: pl.DataFrame, target: pl.DataFrame, cfg: DictConfig,
    features: list[str], categorical: list[str],
) -> tuple[np.ndarray, float]:
    """target 每行的 p(随机) / p(普通)，以及分类器的折外 AUC。

    std、rand 为同一时段的普通与随机样本。按用户分折，每行都由训练时没见过该用户的模型预测。
    """
    params = OmegaConf.to_container(cfg.lgb)
    rounds, patience = params.pop("n_estimators"), params.pop("early_stopping_rounds")
    # 用 logloss 早停：密度比需要概率准确，不只是排序正确
    params |= {"objective": "binary", "metric": "binary_logloss", "seed": _SEED, "verbose": -1}

    def matrix(df: pl.DataFrame) -> np.ndarray:
        return df.select(features).to_numpy()

    k = cfg.debias.n_folds
    x = np.concatenate([matrix(std), matrix(rand)])
    y = np.repeat([0, 1], [std.height, rand.height])
    # 直接由编号取折，只在 target 中出现的用户也有折号
    fold = np.concatenate([std["user_id"].to_numpy(), rand["user_id"].to_numpy()]) % k
    x_target, fold_target = matrix(target), target["user_id"].to_numpy() % k
    oof, ratio = np.empty(y.size), np.empty(target.height)
    for i in range(k):
        held = fold == i
        dtrain = lgb.Dataset(x[~held], label=y[~held], feature_name=features, categorical_feature=categorical)
        booster = lgb.train(params, dtrain, num_boost_round=rounds,
                            valid_sets=[lgb.Dataset(x[held], label=y[held], reference=dtrain)],
                            callbacks=[lgb.early_stopping(patience, verbose=False)])
        oof[held] = booster.predict(x[held])
        rows = fold_target == i
        if rows.any():
            p = np.clip(booster.predict(x_target[rows]), _EPS, 1 - _EPS)
            n_rand = y[~held].sum()
            ratio[rows] = p / (1 - p) * ((~held).sum() - n_rand) / n_rand
    return ratio, compute_auc(y, oof)


def build_weights(cfg: DictConfig, pipe: FeaturePipeline) -> None:
    """为主训练特征逐行写出未截断的权重；其他 tab 几乎没有随机流量，留空"""
    if weights_ready(cfg):
        log.info("密度比权重已存在，跳过")
        return
    ranker = LGBRanker(cfg, pipe)
    features = [f for f in ranker.features if f != "tab_idx"]
    categorical = [f for f in features if f in pipe.sparse]
    in_tab = pl.col("tab") == cfg.debias.tab
    train = read_parquet(feature_dir(cfg) / "train.parquet")
    target = train.filter(in_tab)
    std = target.filter(pl.col("date").is_between(*finetune_days(cfg)))
    rand = load_debias(cfg, "train_random").filter(in_tab)
    ratio, auc = density_ratio(std, rand, target, cfg, features, categorical)

    weight = np.full(train.height, np.nan)
    weight[(train["tab"] == cfg.debias.tab).to_numpy()] = ratio
    out = debias_dir(cfg)
    (out / "density.json").unlink(missing_ok=True)
    write_parquet(pl.DataFrame({"weight": pl.Series(weight).fill_nan(None)}), out / "weights.parquet")
    write_json({"key": density_key(cfg), "auc": auc, "n_std": std.height, "n_rand": rand.height}, out / "density.json")
    log.info(f"密度比：普通 {std.height:,} 条，随机 {rand.height:,} 条，折外 AUC={auc:.4f}")
    for cap in cfg.debias.weight_caps:
        log.info(f"截断 {cap}：有效样本比例 {effective_ratio(clip_weights(ratio, cap)):.3f}")
