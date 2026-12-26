"""Send and fetch files in small parts with a progress bar."""

import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from hafiza.progress import tqdm
from hafiza.remote.bundle import checksum, join_parts, join_script, split_parts
from hafiza.remote.colab import ATTEMPTS, ColabError, Session

CONNECTIONS = 3


def _run_all(action: Callable[[str], None], sizes: Sequence[tuple[str, int]], title: str) -> None:
    """Run the action for every part, and show how many bytes are finished."""
    with (
        tqdm(total=sum(size for _, size in sizes), desc=title, unit="B", unit_scale=True) as bar,
        ThreadPoolExecutor(CONNECTIONS) as pool,
    ):
        jobs = {pool.submit(action, name): size for name, size in sizes}
        try:
            for number, job in enumerate(as_completed(jobs), start=1):
                job.result()
                bar.set_postfix_str(f"part {number}/{len(sizes)}", refresh=False)
                bar.update(jobs[job])
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def send(session: Session, archive: Path, remote: str) -> None:
    """Send an archive in parts, then check and unpack it in a new remote folder."""
    with tempfile.TemporaryDirectory() as folder:
        parts = split_parts(archive, Path(folder))
        session.ask(
            "import pathlib, shutil\n"
            f"shutil.rmtree({remote!r}, ignore_errors=True)\n"
            f"pathlib.Path({remote!r}, 'parts').mkdir(parents=True)\n"
            "answer = True"
        )

        def upload(name: str) -> None:
            session.upload(Path(folder) / name, f"{remote}/parts/{name}")

        _run_all(upload, [(part.name, part.stat().st_size) for part in parts], "Uploading")
        checksums = [checksum(part) for part in parts]
        session.ask(join_script(f"{remote}/parts", remote, checksums), seconds=300)


def fetch(session: Session, remote: str, folder: str, output: Path) -> list[str]:
    """Pack a remote folder, download it in parts and unpack it. Return the file names."""
    print("Packing the results on Colab")
    program = (
        "from pathlib import Path; from hafiza.remote.bundle import pack_parts; "
        f"pack_parts(Path({folder!r}), Path('results'))"
    )
    listing = session.ask(
        f"""
import json, os, subprocess, sys
result = subprocess.run(
    [sys.executable, "-c", {program!r}], cwd={remote!r},
    env=os.environ | {{"PYTHONPATH": "{remote}/src"}}, capture_output=True, text=True, check=True,
)
answer = json.loads(result.stdout)
""",
        seconds=600,
    )
    if not isinstance(listing, list) or not listing:
        raise ColabError(f"There are no results on Colab: {listing}")
    checksums = {name: value for name, _, value in listing}
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as parts:

        def download(name: str) -> None:
            for _ in range(ATTEMPTS):
                session.download(f"{remote}/results/{name}", Path(parts) / name)
                if checksum(Path(parts) / name) == checksums[name]:
                    return
            raise ColabError(f"{name} arrived damaged")

        _run_all(download, [(name, size) for name, size, _ in listing], "Downloading")
        unpacked = Path(parts) / "unpacked"
        join_parts(Path(parts), list(checksums.values()), unpacked)
        names = sorted(path.name for path in unpacked.iterdir())
        # Older files are only replaced after everything has arrived.
        for name in names:
            (unpacked / name).replace(output / name)
    return names
