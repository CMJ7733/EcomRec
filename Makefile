.PHONY: install test test-core test-torch test-faiss test-smoke test-smoke-m4 lint smoke

PYTHON := python

install:
	$(PYTHON) -m pip install -e ".[dev]"

# macOS 上 LightGBM、torch、faiss 同进程会死锁，加载 torch 或 faiss 的测试各自单独一个进程。make -j5 test 可并行
TORCH_TESTS := $(wildcard tests/test_trainer.py tests/test_multitask.py tests/test_net_run.py tests/test_debias.py tests/test_replay_net.py tests/test_sequence.py tests/test_two_tower.py)

test: test-core test-torch test-faiss test-smoke test-smoke-m4

test-core:
	$(PYTHON) -m pytest -q $(addprefix --ignore=,$(TORCH_TESTS) tests/test_ann.py tests/test_smoke.py tests/test_smoke_m4.py)

test-torch:
	$(PYTHON) -m pytest -q $(TORCH_TESTS)

test-faiss:
	$(PYTHON) -m pytest -q tests/test_ann.py

test-smoke:
	$(PYTHON) -m pytest -q tests/test_smoke.py

test-smoke-m4:
	$(PYTHON) -m pytest -q tests/test_smoke_m4.py

lint:
	ruff check src tests scripts

# 用合成数据跑通全链路（CPU，不联网）
smoke:
	$(PYTHON) scripts/run_smoke.py
