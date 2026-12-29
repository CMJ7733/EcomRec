from __future__ import annotations

import hashlib
import io
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from feedrec.data.download import dataset_files, download, extract, fetch_all

BODY = bytes(range(256)) * 5000
MD5 = hashlib.md5(BODY).hexdigest()


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            rng = self.headers.get("Range")
            srv.ranges.append(rng)
            start = int(rng[6:-1]) if rng and srv.support_range else 0
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            self.wfile.write(BODY[start:])

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    srv.ranges, srv.support_range = [], True
    srv.url = f"http://127.0.0.1:{srv.server_port}/f"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def test_download_ok(server, tmp_path):
    dest = tmp_path / "sub" / "f"
    download(server.url, dest, MD5)
    assert dest.read_bytes() == BODY
    assert [p.name for p in dest.parent.iterdir()] == ["f"]


def test_bad_md5_raises(server, tmp_path):
    with pytest.raises(ValueError, match="MD5"):
        download(server.url, tmp_path / "f", "0" * 32)
    assert list(tmp_path.iterdir()) == []


def test_skip_when_valid(server, tmp_path):
    (tmp_path / "f").write_bytes(BODY)
    download(server.url, tmp_path / "f", MD5)
    assert server.ranges == []


@pytest.mark.parametrize("support_range", [True, False])
def test_resume_partial(server, tmp_path, support_range):
    server.support_range = support_range
    (tmp_path / "f.part").write_bytes(BODY[:1000])
    download(server.url, tmp_path / "f", MD5)
    assert server.ranges == ["bytes=1000-"]
    assert (tmp_path / "f").read_bytes() == BODY


def test_extract_skips_forbidden(tmp_path):
    tar = tmp_path / "a.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        for name in ("K/data/log_x.csv", "K/data/video_features_statistic_pure.csv"):
            info = tarfile.TarInfo(name)
            info.size = 3
            t.addfile(info, io.BytesIO(b"a\n1"))
    extract(tar, tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").rglob("*.csv")] == ["log_x.csv"]


def test_fetch_all_skips_everything_when_done(server, tmp_path):
    """重跑时不应再对 Drive 上数 GB 的文件做校验和解压"""
    tar = tmp_path / "src.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        info = tarfile.TarInfo("K/a.csv")
        info.size = 1
        t.addfile(info, io.BytesIO(b"1"))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "x.tar.gz").write_bytes(tar.read_bytes())
    files = {"x.tar.gz": ("http://unused", hashlib.md5(tar.read_bytes()).hexdigest()), "f": (server.url, MD5)}
    fetch_all(raw, files)
    assert (raw / "K/a.csv").exists() and len(server.ranges) == 1
    (raw / "f").write_bytes(b"")  # 若再次校验就会重新下载
    fetch_all(raw, files)
    assert len(server.ranges) == 1


def test_dataset_files():
    f = dataset_files("KuaiRand-1K")
    assert f["KuaiRand-1K.tar.gz"][1] == "6b0b9c8222d67fcd4c676218edca3f1f"
    assert f["kuairand_video_captions.csv"][1] == "9fd4e7587ffd0c8dc289d013858fb229"
    assert "kuairand_video_categories.csv" in f and "KuaiRand-Pure.tar.gz" not in f
    # Pure 的清单决定 done.json，变了就会重新下载
    assert set(dataset_files("KuaiRand-Pure")) == {"KuaiRand-Pure.tar.gz", "kuairand_video_categories.csv"}
    with pytest.raises(ValueError, match="27K"):
        dataset_files("KuaiRand-27K")
