"""KuaiRand 下载：断点续传 + MD5 校验"""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

import requests
from tqdm.auto import tqdm

from feedrec.data.schema import FORBIDDEN_FILE_PREFIX
from feedrec.utils.io import write_json
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

_MAIN, _EXTRA = "https://zenodo.org/records/10439422/files", "https://zenodo.org/records/18159199/files"
# 数据集 → {文件名: (地址, MD5)}，取自官方 README
_CATEGORIES = {"kuairand_video_categories.csv": (
    f"{_EXTRA}/kuairand_video_categories.csv", "8a4c772d3d8f8cf65fa1e1eb896f4177")}
_DATASETS = {
    "KuaiRand-Pure": {
        "KuaiRand-Pure.tar.gz": (f"{_MAIN}/KuaiRand-Pure.tar.gz", "0820331067a3784d9691136f772b35a7"),
        **_CATEGORIES,
    },
    "KuaiRand-1K": {
        "KuaiRand-1K.tar.gz": (f"{_MAIN}/KuaiRand-1K.tar.gz", "6b0b9c8222d67fcd4c676218edca3f1f"),
        **_CATEGORIES,
        "kuairand_video_captions.csv": (
            f"{_EXTRA}/kuairand_video_captions.csv", "9fd4e7587ffd0c8dc289d013858fb229"),
    },
}
_CHUNK = 1 << 20


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, md5: str) -> None:
    dest = Path(dest)
    if dest.exists() and _md5(dest) == md5:
        log.info(f"已存在且校验通过，跳过：{dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        # 416：分片已完整，直接进入校验
        if r.status_code != 416:
            r.raise_for_status()
            resumed = r.status_code == 206
            offset = offset if resumed else 0
            total = offset + int(r.headers.get("Content-Length", 0))
            with open(part, "ab" if resumed else "wb") as f, tqdm(
                total=total, initial=offset, unit="B", unit_scale=True, desc=dest.name
            ) as bar:
                for chunk in r.iter_content(_CHUNK):
                    f.write(chunk)
                    bar.update(len(chunk))
    if _md5(part) != md5:
        part.unlink()
        raise ValueError(f"MD5 校验失败：{dest.name}，已删除分片，请重新运行")
    os.replace(part, dest)


def extract(tar: Path, dest: Path) -> None:
    """解压，跳过禁用的统计表"""
    with tarfile.open(tar) as t:
        members = [m for m in t.getmembers() if not Path(m.name).name.startswith(FORBIDDEN_FILE_PREFIX)]
        t.extractall(dest, members=members, filter="data")


def dataset_files(dataset: str) -> dict[str, tuple[str, str]]:
    if dataset not in _DATASETS:
        raise ValueError(f"未知数据集：{dataset}，可选 {list(_DATASETS)}")
    return _DATASETS[dataset]


def fetch_all(raw_dir: Path, files: dict[str, tuple[str, str]]) -> None:
    """下载、校验并解压。全部完成后写标记，重跑时直接跳过"""
    raw_dir = Path(raw_dir)
    marker, want = raw_dir / "done.json", {name: md5 for name, (_, md5) in files.items()}
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == want:
        log.info("原始数据已就绪，跳过下载")
        return
    for name, (url, md5) in files.items():
        download(url, raw_dir / name, md5)
        if name.endswith(".tar.gz"):
            extract(raw_dir / name, raw_dir)
    write_json(want, marker)
