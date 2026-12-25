.PHONY: install test lint smoke

PYTHON := python

install:
	$(PYTHON) -m pip install -e ".[dev]"

# macOS 上 LightGBM 与 torch 同进程会死锁，加载 torch 的测试单独运行
test:
	$(PYTHON) -m pytest -q --ignore=tests/test_trainer.py
	$(PYTHON) -m pytest -q tests/test_trainer.py

lint:
	ruff check src tests scripts

# 用合成数据跑通全链路（CPU，不联网）
smoke:
	$(PYTHON) scripts/run_smoke.py
