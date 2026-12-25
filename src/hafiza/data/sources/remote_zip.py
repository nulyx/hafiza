"""Download files from the web, also single files out of large zip archives."""

import gzip
import http.client
import io
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path

ATTEMPTS = 6
CHUNK_BYTES = 256 * 1024
LOCAL_HEADER_BYTES = 30
# The table of contents is at the end of an archive and usually fits in this.
TAIL_BYTES = 64 * 1024


def open_url(url: str, first: int | None = None, last: int | None = None):
    """Open a web address, optionally only a byte range. A negative first counts from the end."""
    headers = {}
    if first is not None:
        headers["Range"] = f"bytes={first}" if first < 0 else f"bytes={first}-{last}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def with_retries[T](action: Callable[[], T]) -> T:
    """Run the action again after a pause if the connection or the server fails."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except (OSError, EOFError, http.client.HTTPException, zlib.error) as error:
            status = error.code if isinstance(error, urllib.error.HTTPError) else None
            permanent = status is not None and status < 500 and status not in (408, 429)
            if permanent or attempt == ATTEMPTS:
                raise
            time.sleep(min(60, 2**attempt) if status != 429 else 60)
    raise AssertionError("unreachable")


def read_url(url: str) -> bytes:
    """Return a small web file."""

    def read() -> bytes:
        with open_url(url) as response:
            return response.read()

    return with_retries(read)


def save(content: bytes, target: Path) -> None:
    """Write a file in one step, so that a file with the final name is always complete."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(content)
    partial.replace(target)


def download_gzip(url: str, target: Path) -> None:
    """Download a compressed file and check that it is not damaged."""

    def download() -> bytes:
        with open_url(url) as response:
            content = response.read()
        # This compares the checksum at the end of the file.
        gzip.decompress(content)
        return content

    save(with_retries(download), target)


class _RemoteFile(io.RawIOBase):
    """Let zipfile read an archive on the web as if it were a local file."""

    def __init__(self, url: str):
        self.url, self.position = url, 0

        def read_tail() -> tuple[bytes, int]:
            with open_url(url, -TAIL_BYTES) as response:
                size = int(response.headers["Content-Range"].rpartition("/")[2])
                return response.read(), size

        self.tail, self.size = with_retries(read_tail)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0

        in_tail = self.position - (self.size - len(self.tail))

        def read() -> bytes:
            if in_tail >= 0:
                return self.tail[in_tail : in_tail + count]
            with open_url(self.url, self.position, self.position + count - 1) as response:
                return response.read()

        content = with_retries(read)
        buffer[: len(content)] = content
        self.position += len(content)
        return len(content)


def list_members(url: str) -> list[zipfile.ZipInfo]:
    """Return the table of contents of an archive on the web."""
    with zipfile.ZipFile(io.BufferedReader(_RemoteFile(url), 64 * 1024)) as archive:
        return [member for member in archive.infolist() if not member.is_dir()]


def download_member(
    url: str, member: zipfile.ZipInfo, target: Path, on_bytes: Callable[[int], None]
) -> None:
    """Download and unpack one file of the archive, and check that it is not damaged."""
    # The size of the local header is only known after reading it, so ask for a bit more.
    last = member.header_offset + LOCAL_HEADER_BYTES + 4096 + member.compress_size

    def download() -> bytes:
        content, reported = bytearray(), 0
        try:
            with open_url(url, member.header_offset, last) as response:
                while chunk := response.read(CHUNK_BYTES):
                    content += chunk
                    new = min(len(content), member.compress_size) - reported
                    on_bytes(new)
                    reported += new
            start = LOCAL_HEADER_BYTES + sum(
                int.from_bytes(content[at : at + 2], "little") for at in (26, 28)
            )
            packed = bytes(content[start : start + member.compress_size])
            if member.compress_type == zipfile.ZIP_STORED:
                unpacked = packed
            elif member.compress_type == zipfile.ZIP_DEFLATED:
                unpacked = zlib.decompress(packed, -zlib.MAX_WBITS)
            else:
                raise ValueError(f"Unsupported compression in {member.filename}")
            if zlib.crc32(unpacked) != member.CRC:
                raise EOFError(f"{member.filename} arrived damaged")
            return unpacked
        except Exception:
            on_bytes(-reported)
            raise

    save(with_retries(download), target)
