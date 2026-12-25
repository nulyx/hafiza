"""Send the training to a running Colab session and follow it.

Usage:
    colab new -s hafiza --gpu T4
    python -m hafiza.remote.colab send              (later: send --code-only)
    python -m hafiza.remote.colab start --seeds 3
    python -m hafiza.remote.colab status
    python -m hafiza.remote.colab fetch
    colab stop -s hafiza
"""

import argparse
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hafiza.remote.bundle import build_bundle, checksum, join_script, split_parts

SESSION = "hafiza"
REMOTE = "/content/hafiza"
ATTEMPTS = 4


def colab(*arguments: str, code: str | None = None) -> str:
    """Run one Colab CLI command and return its output."""
    program = Path(sys.executable).with_name("colab")
    # Without code the input is empty, so the command can never wait for an answer.
    result = subprocess.run(
        [program, *arguments], input=code or "", capture_output=True, text=True, timeout=600
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"colab {arguments[0]} failed: {(result.stderr or result.stdout)[-800:]}"
        )
    return result.stdout


def execute(code: str) -> str:
    """Run Python code on the Colab machine."""
    return colab("exec", "-s", SESSION, "--timeout", "300", code=code)


def upload(path: Path, remote: str) -> None:
    """Upload one small file and try again if the connection fails."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            colab("upload", "-s", SESSION, str(path), remote)
            return
        except (RuntimeError, subprocess.TimeoutExpired):
            if attempt == ATTEMPTS:
                raise
            time.sleep(2**attempt)


def send(data_dir: Path | None) -> None:
    """Send code and data in small parts, then check and unpack them on the machine."""
    with tempfile.TemporaryDirectory() as folder:
        parts = split_parts(build_bundle(data_dir), Path(folder))
        execute(
            f"import pathlib; pathlib.Path('{REMOTE}/parts').mkdir(parents=True, exist_ok=True)"
        )
        start = time.monotonic()
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(upload, part, f"{REMOTE}/parts/{part.name}") for part in parts]
            for number, job in enumerate(jobs, start=1):
                job.result()
                print(f"part {number}/{len(parts)}, {time.monotonic() - start:.0f} s", flush=True)
        script = join_script(f"{REMOTE}/parts", REMOTE, [checksum(part) for part in parts])
        print(execute(script).strip())


def start(arguments: list[str]) -> None:
    """Start the training in the background, so that it survives a lost connection."""
    command = ["python", "-m", "hafiza.training.run", "--data-dir", "data", "--output", "run"]
    print(
        execute(f"""
import os, subprocess
log = open("{REMOTE}/train.log", "w")
process = subprocess.Popen(
    {command + arguments!r}, cwd="{REMOTE}", stdout=log, stderr=subprocess.STDOUT,
    env=os.environ | {{"PYTHONPATH": "{REMOTE}/src"}}, start_new_session=True,
)
print("started", process.pid)
""").strip()
    )


def status() -> None:
    """Print the end of the training log."""
    print(execute(f"print(open('{REMOTE}/train.log').read()[-3000:])").strip())


def fetch(output: Path) -> None:
    """Download the results and the trained models."""
    listing = execute(f"import os; print('\\n'.join(sorted(os.listdir('{REMOTE}/run'))))")
    names = [name for name in listing.split() if name.endswith((".json", ".csv", ".pt"))]
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [
            pool.submit(
                colab, "download", "-s", SESSION, f"{REMOTE}/run/{name}", str(output / name)
            )
            for name in names
        ]
        for job in jobs:
            job.result()
    print(f"{len(names)} files saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["send", "start", "status", "fetch"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/cnn"))
    parser.add_argument("--code-only", action="store_true")
    options, extra = parser.parse_known_args()
    if extra and options.action != "start":
        parser.error(f"unknown arguments: {' '.join(extra)}")
    if options.action == "send":
        send(None if options.code_only else options.data_dir)
    elif options.action == "start":
        start(extra)
    elif options.action == "status":
        status()
    else:
        fetch(options.output)
