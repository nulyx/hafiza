import gzip
import io
import random
import zipfile
from pathlib import Path

import pytest

from hafiza.data.sources import remote_zip
from hafiza.data.sources.transfer import Item, download_items

NOISE = random.Random(0).randbytes(300_000)
FILES = {"a/noise.bin": NOISE, "a/text.txt": b"hello " * 5000, "b/empty.txt": b""}


class Response(io.BytesIO):
    def __init__(self, content, headers):
        super().__init__(content)
        self.headers = headers


@pytest.fixture
def web(monkeypatch):
    """Serve an archive like a web server that supports byte ranges."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in FILES.items():
            archive.writestr(name, content)
    state = {"content": buffer.getvalue(), "bytes": 0, "cut_next": 0}

    def open_url(url, first=None, last=None):
        content = state["content"][first : None if last is None else last + 1]
        if state["cut_next"] and len(content) > 1000:
            state["cut_next"] -= 1
            content = content[:1000]
        state["bytes"] += len(content)
        return Response(content, {"Content-Range": f"bytes 0-0/{len(state['content'])}"})

    monkeypatch.setattr(remote_zip, "open_url", open_url)
    monkeypatch.setattr(remote_zip.time, "sleep", lambda seconds: None)
    return state


def test_members_are_downloaded_without_the_rest(web, tmp_path):
    members = {member.filename: member for member in remote_zip.list_members("url")}
    assert set(members) == set(FILES)
    web["bytes"] = 0
    remote_zip.download_member("url", members["a/text.txt"], tmp_path / "x/text.txt", int)
    assert (tmp_path / "x/text.txt").read_bytes() == FILES["a/text.txt"]
    assert web["bytes"] < 10_000


def test_broken_connection_is_repeated_and_counted_once(web, tmp_path):
    member = remote_zip.list_members("url")[0]
    web["cut_next"] = 2
    counts = []
    remote_zip.download_member("url", member, tmp_path / "noise.bin", counts.append)
    assert (tmp_path / "noise.bin").read_bytes() == NOISE
    assert sum(counts) == member.compress_size
    assert [path.name for path in tmp_path.iterdir()] == ["noise.bin"]


def test_finished_files_are_skipped(web, tmp_path):
    items = [
        Item("url", member, tmp_path / Path(member.filename))
        for member in remote_zip.list_members("url")
    ]
    (tmp_path / "a").mkdir()
    (tmp_path / "a/noise.bin").write_bytes(b"already here")
    download_items(items, "test")
    assert (tmp_path / "a/noise.bin").read_bytes() == b"already here"
    assert (tmp_path / "a/text.txt").read_bytes() == FILES["a/text.txt"]


def test_damaged_compressed_file_is_downloaded_again(web, tmp_path):
    web["content"] = gzip.compress(NOISE)
    web["cut_next"] = 1
    remote_zip.download_gzip("url", tmp_path / "scan.nii.gz")
    assert gzip.decompress((tmp_path / "scan.nii.gz").read_bytes()) == NOISE
