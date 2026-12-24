from __future__ import annotations

import numpy as np
import pytest

from feedrec.eval.rank_metrics import gauc, user_day_auc
from feedrec.rank.lgb import LGBRanker
from feedrec.rank.popularity import PopularityRanker


@pytest.fixture(scope="module")
def lgbm(cfg, feats, pipe):
    return LGBRanker(cfg, pipe).fit(feats["train"], feats["valid"], "long_view", seed=42)


def _gauc(df, score):
    return gauc(user_day_auc(df["long_view"].to_numpy(), score, df["user_id"].to_numpy(), df["date"].to_numpy()))


def test_popularity_recovers_probability(cfg, feats, pipe):
    v = feats["valid"]
    p = PopularityRanker(cfg, pipe).fit(feats["train"], v, "long_view", seed=42).predict(v)
    assert p.shape == (v.height,) and p.min() > 0 and p.max() < 1
    # 还原为真实概率，而不是标准化后的 z 值：均值应接近真实长播率
    assert p.mean() == pytest.approx(v["long_view"].mean(), abs=0.03)


def test_lgb_learns(lgbm, feats):
    p = lgbm.predict(feats["valid"])
    assert p.shape == (feats["valid"].height,) and 0 <= p.min() and p.max() <= 1
    assert _gauc(feats["valid"], p) > 0.55


@pytest.mark.parametrize("cls", [PopularityRanker, LGBRanker])
def test_save_load_same_prediction(cls, cfg, feats, pipe, tmp_path):
    m = cls(cfg, pipe).fit(feats["train"], feats["valid"], "long_view", seed=42)
    m.save(tmp_path)
    np.testing.assert_array_equal(cls(cfg, pipe).load(tmp_path).predict(feats["valid"]),
                                  m.predict(feats["valid"]))


def test_load_missing_model_fails(cfg, pipe, tmp_path):
    with pytest.raises(FileNotFoundError, match="stage=valid"):
        LGBRanker(cfg, pipe).load(tmp_path)


def test_high_cardinality_ids_excluded(lgbm):
    assert not {"user_id_idx", "video_id_idx", "author_id_idx"} & set(lgbm.features)
    assert "tab_idx" in lgbm.features
