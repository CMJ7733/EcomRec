"""KuaiRand 下载：断点续传 + MD5 校验"""
from __future__ import annotations

import hashlib
import os
import tarfile
from pathlib import Path

import requests
from tqdm.auto import tqdm

from feedrec.data.schema import FORBIDDEN_FILE_PREFIX
from feedrec.utils.logger import get_logger

log = get_logger(__name__)

# 文件名 → (地址, MD5)，取自官方 README
FILES = {
    "KuaiRand-Pure.tar.gz": (
        "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz",
        "0820331067a3784d9691136f772b35a7",
    ),
    "kuairand_video_categories.csv": (
        "https://zenodo.org/records/18159199/files/kuairand_video_categories.csv",
        "8a4c772d3d8f8cf65fa1e1eb896f4177",
    ),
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
