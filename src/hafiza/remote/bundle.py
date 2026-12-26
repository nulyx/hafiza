"""Pack files into an archive and split it into parts that are small enough for Colab."""

import hashlib
import io
import json
import shutil
import tarfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

import hafiza
from hafiza.data.region import HIPPOCAMPUS

# Large transfers to and from Colab fail, so files are sent in parts of this size.
PART_BYTES = 5_000_000
# Age, sex and scanner details are not needed for training and stay on this computer.
SENT_COLUMNS = ("person_id", "label", "cohort", "fold")


def _add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    # Without a real time Python may keep using the compiled copy of an older version.
    info.mtime = int(time.time())
    archive.addfile(info, io.BytesIO(content))


def pack_source(
    target: Path,
    data_dir: Path | None = None,
    images: Sequence[str] = (HIPPOCAMPUS.file,),
    columns: Sequence[str] = SENT_COLUMNS,
    files: Mapping[str, Path] | None = None,
) -> None:
    """Write a tar.gz with the package source and, if a folder is given, its data.

    Only the given columns of the scan tables are sent. `files` are added under their names.
    """
    with tarfile.open(target, mode="w:gz", compresslevel=6) as archive:
        source = Path(hafiza.__file__).parent
        for path in sorted(source.rglob("*.py")):
            _add_bytes(
                archive, f"src/hafiza/{path.relative_to(source).as_posix()}", path.read_bytes()
            )
        for prefix in ("", "external_") if data_dir else ():
            if (data_dir / f"{prefix}scans.csv").is_file():
                table = pd.read_csv(data_dir / f"{prefix}scans.csv")
                table = table[[column for column in columns if column in table]]
                _add_bytes(archive, f"data/{prefix}scans.csv", table.to_csv(index=False).encode())
                for name in images:
                    archive.add(data_dir / f"{prefix}{name}", f"data/{prefix}{name}")
        for name, path in (files or {}).items():
            archive.add(path, name)


def pack_folder(folder: Path, target: Path) -> None:
    """Write a tar.gz with the files of a folder."""
    with tarfile.open(target, mode="w:gz", compresslevel=6) as archive:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                archive.add(path, path.name)


def split_parts(source: Path, folder: Path, size: int = PART_BYTES) -> list[Path]:
    """Copy the file into numbered part files and return them in order."""
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    with source.open("rb") as content:
        while chunk := content.read(size):
            parts.append(folder / f"part{len(parts):04d}")
            parts[-1].write_bytes(chunk)
    return parts


def join_parts(folder: Path, checksums: list[str], target: Path) -> None:
    """Check the parts, unpack them into the target folder and delete them."""
    parts = [folder / f"part{number:04d}" for number in range(len(checksums))]
    bad = [
        number
        for number, part in enumerate(parts)
        if not part.exists() or checksum(part) != checksums[number]
    ]
    if bad:
        raise ValueError(f"damaged or missing parts: {bad}")
    joined = folder / "joined"
    with joined.open("wb") as output:
        for part in parts:
            with part.open("rb") as content:
                shutil.copyfileobj(content, output)
            part.unlink()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(joined, mode="r:gz") as archive:
        archive.extractall(target, filter="data")
    joined.unlink()


def join_script(folder: str, target: str, checksums: list[str]) -> str:
    """Return Python code that joins the parts on a machine without this package.

    The code can run again after it has finished, and then does nothing.
    """
    return f"""
import hashlib, pathlib, tarfile
folder, checksums = pathlib.Path({folder!r}), {checksums!r}
finished, joined = folder / "finished", folder / "joined"
if not finished.exists():
    parts = [folder / f"part{{number:04d}}" for number in range(len(checksums))]
    contents = [part.read_bytes() if part.exists() else b"" for part in parts]
    bad = [n for n, c in enumerate(contents) if hashlib.sha256(c).hexdigest() != checksums[n]]
    if bad:
        raise SystemExit(f"damaged or missing parts: {{bad}}")
    joined.write_bytes(b"".join(contents))
    with tarfile.open(joined, mode="r:gz") as archive:
        archive.extractall({target!r}, filter="data")
    finished.touch()
    for part in [*parts, joined]:
        part.unlink()
answer = True
"""


def checksum(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_parts(folder: Path, parts_folder: Path) -> None:
    """Pack a folder into parts and print their names, sizes and checksums."""
    shutil.rmtree(parts_folder, ignore_errors=True)
    parts_folder.mkdir(parents=True)
    pack_folder(folder, parts_folder / "packed")
    parts = split_parts(parts_folder / "packed", parts_folder)
    (parts_folder / "packed").unlink()
    print(json.dumps([(part.name, part.stat().st_size, checksum(part)) for part in parts]))
