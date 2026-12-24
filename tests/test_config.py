from __future__ import annotations

from feedrec.config import config_hash, load_config


def test_override_and_hash():
    a, b = load_config("smoke"), load_config("smoke", ["lgb.num_leaves=7"])
    assert b.lgb.num_leaves == 7
    assert config_hash(a) != config_hash(b)
    assert len(config_hash(a)) == 12


def test_hash_ignores_paths():
    a = load_config("smoke")
    b = load_config("smoke", ["work_dir=/other", "local_cache=/tmp/x"])
    assert config_hash(a) == config_hash(b)


def test_pure_split_dates():
    cfg = load_config("pure")
    assert cfg.split.train == ["2022-04-11", "2022-04-24"]
    assert cfg.seeds == [42, 2026, 7733]
    assert cfg.split_locked is False
