"""文件读写：所有写入先落临时文件再改名，避免中断后留下半个文件"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import polars as pl


def read_parquet(path: str | Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def atomic_write(path: str | Path, writer: Callable[[Path], object]) -> None:
    """writer 负责写临时文件；只有写完才会替换目标文件"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_parquet(df: pl.DataFrame, path: str | Path) -> None:
    atomic_write(path, df.write_parquet)


def write_text(text: str, path: str | Path) -> None:
    atomic_write(path, lambda p: p.write_text(text, encoding="utf-8"))


def write_json(obj: object, path: str | Path) -> None:
    write_text(json.dumps(obj, ensure_ascii=False, indent=2), path)
