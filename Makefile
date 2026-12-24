.PHONY: install test lint smoke

PYTHON := python

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

lint:
	ruff check src tests scripts

# 用合成数据跑通全链路（CPU，不联网）
smoke:
	$(PYTHON) scripts/run_smoke.py
