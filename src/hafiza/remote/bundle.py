"""Pack the code and the training data, and split the pack into small parts."""

import hashlib
import io
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import hafiza

# Large uploads to Colab fail, so files are sent in parts of this size.
PART_BYTES = 5_000_000
# Age, sex and scanner details are not needed for training and stay on this computer.
SENT_COLUMNS = ["person_id", "label", "cohort", "fold"]


def _add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    # Without a real time Python may keep using the compiled copy of an older version.
    info.mtime = int(time.time())
    archive.addfile(info, io.BytesIO(content))


def _add_data(archive: tarfile.TarFile, data_dir: Path) -> None:
    for prefix in ("", "external_"):
        if not (data_dir / f"{prefix}scans.csv").is_file():
            continue
        crops = io.BytesIO()
        source = np.load(data_dir / f"{prefix}crops.npy", mmap_mode="r")
        np.save(crops, source.astype(np.float16))
        table = pd.read_csv(data_dir / f"{prefix}scans.csv")
        table = table[[column for column in SENT_COLUMNS if column in table]]
        _add_bytes(archive, f"data/{prefix}scans.csv", table.to_csv(index=False).encode())
        _add_bytes(archive, f"data/{prefix}crops.npy", crops.getvalue())


def build_bundle(data_dir: Path) -> bytes:
    """Return a tar.gz with the package source and the training data."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=6) as archive:
        _add_data(archive, data_dir)
        source = Path(hafiza.__file__).parent
        for path in sorted(source.rglob("*.py")):
            _add_bytes(
                archive, f"src/hafiza/{path.relative_to(source).as_posix()}", path.read_bytes()
            )
    return buffer.getvalue()


def split_parts(content: bytes, folder: Path, size: int = PART_BYTES) -> list[Path]:
    """Write the content as numbered part files and return them in order."""
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for number, start in enumerate(range(0, len(content), size)):
        part = folder / f"part{number:04d}"
        part.write_bytes(content[start : start + size])
        parts.append(part)
    return parts


def join_script(folder: str, target: str, checksums: list[str]) -> str:
    """Return Python code that checks the parts, unpacks them into target and deletes them."""
    return f"""
import hashlib, io, pathlib, tarfile
folder, checksums = pathlib.Path({folder!r}), {checksums!r}
parts = [folder / f"part{{number:04d}}" for number in range(len(checksums))]
contents = [part.read_bytes() if part.exists() else b"" for part in parts]
bad = [n for n, c in enumerate(contents) if hashlib.sha256(c).hexdigest() != checksums[n]]
if bad:
    raise SystemExit(f"damaged or missing parts: {{bad}}")
with tarfile.open(fileobj=io.BytesIO(b"".join(contents)), mode="r:gz") as archive:
    archive.extractall({target!r}, filter="data")
for part in parts:
    part.unlink()
print("unpacked", len(parts), "parts")
"""


def checksum(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
