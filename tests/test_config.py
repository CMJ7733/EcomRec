from __future__ import annotations

from feedrec.config import digest, load_config


def test_override_and_hash():
    a, b = load_config("smoke"), load_config("smoke", ["lgb.num_leaves=7"])
    assert b.lgb.num_leaves == 7
    assert digest(a.lgb) != digest(b.lgb) and digest(a.deepfm) == digest(b.deepfm)
    assert len(digest(a)) == 12


def test_pure_split_dates():
    cfg = load_config("pure")
    assert cfg.split.train == ["2022-04-11", "2022-04-24"]
    assert cfg.seeds == [42, 2026, 7733]
    assert cfg.split_locked is True and cfg.single_column_tabs == [1, 2, 4, 5, 6]
