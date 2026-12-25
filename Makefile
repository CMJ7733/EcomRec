.PHONY: install test test-core test-torch lint smoke

PYTHON := python

install:
	$(PYTHON) -m pip install -e ".[dev]"

# macOS 上 LightGBM 与 torch 同进程会死锁，加载 torch 的测试单独一个进程。make -j2 test 可并行
TORCH_TESTS := $(wildcard tests/test_trainer.py tests/test_multitask.py tests/test_net_run.py)

test: test-core test-torch

test-core:
	$(PYTHON) -m pytest -q $(addprefix --ignore=,$(TORCH_TESTS))

test-torch:
	$(PYTHON) -m pytest -q $(TORCH_TESTS)

lint:
	ruff check src tests scripts

# 用合成数据跑通全链路（CPU，不联网）
smoke:
	$(PYTHON) scripts/run_smoke.py
