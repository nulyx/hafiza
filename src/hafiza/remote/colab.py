"""Control a Google Colab machine with the official command line tool."""

import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from hafiza.remote.bundle import build_bundle, checksum, join_script, split_parts

SESSION = "hafiza"
REMOTE = "/content/hafiza"
PROGRAM = [str(Path(sys.executable).with_name("colab"))]
ATTEMPTS = 4
# Answers are marked, because the tool prints other lines as well.
MARK = "HAFIZA-ANSWER:"


class ColabError(RuntimeError):
    """A Colab command failed."""


def colab(*arguments: str, code: str = "", timeout: float = 600) -> str:
    """Run one Colab command and return its output."""
    try:
        # The input is never open-ended, so the command cannot wait for an answer.
        result = subprocess.run(
            [*PROGRAM, *arguments], input=code, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as error:
        raise ColabError(f"colab {arguments[0]} took too long") from error
    except FileNotFoundError as error:
        raise ColabError(
            'The Colab tool is missing. Install it with: .venv/bin/pip install -e ".[colab]"'
        ) from error
    if result.returncode != 0:
        output = (result.stderr or result.stdout).strip()
        raise ColabError(f"colab {arguments[0]} failed: {output[-800:]}")
    return result.stdout


def retry(*arguments: str, code: str = "", timeout: float = 300) -> str:
    """Run a Colab command that is safe to repeat, and try again if it fails."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return colab(*arguments, code=code, timeout=timeout)
        except ColabError:
            if attempt == ATTEMPTS:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def execute(code: str) -> str:
    """Run Python code on the Colab machine and return what it prints."""
    return colab("exec", "-s", SESSION, "--timeout", "300", code=code)


def ask(code: str) -> object:
    """Run code that stores its result in `answer`, and return that result."""
    script = f"{code}\nimport json\nprint({MARK!r} + json.dumps(answer))\n"
    output = retry("exec", "-s", SESSION, "--timeout", "60", code=script, timeout=120)
    for line in output.splitlines():
        if MARK in line:
            return json.loads(line.split(MARK, 1)[1])
    raise ColabError(f"Unexpected answer from Colab: {output.strip()[-800:]}")


def session_exists() -> bool:
    """Tell whether the session of this project is open."""
    return f"[{SESSION}]" in colab("sessions", timeout=120)


def open_session(gpu: str) -> None:
    """Open a new session with the given graphics card."""
    colab("new", "-s", SESSION, "--gpu", gpu)


def close_session() -> None:
    """Close the session, so that it does not use up any more compute units."""
    retry("stop", "-s", SESSION)


def send(data_dir: Path) -> None:
    """Send code and data in small parts, then check and unpack them on the machine."""
    print("Packing the data")
    with tempfile.TemporaryDirectory() as folder:
        parts = split_parts(build_bundle(data_dir), Path(folder))
        ask(
            "import pathlib, shutil\n"
            f"shutil.rmtree('{REMOTE}', ignore_errors=True)\n"
            f"pathlib.Path('{REMOTE}/parts').mkdir(parents=True)\n"
            "answer = True"
        )
        size = sum(part.stat().st_size for part in parts)
        with (
            tqdm(total=size, desc="Uploading", unit="B", unit_scale=True) as bar,
            ThreadPoolExecutor(3) as pool,
        ):
            jobs = {
                pool.submit(
                    retry, "upload", "-s", SESSION, str(part), f"{REMOTE}/parts/{part.name}"
                ): part
                for part in parts
            }
            for number, job in enumerate(as_completed(jobs), start=1):
                job.result()
                bar.update(jobs[job].stat().st_size)
                bar.set_postfix_str(f"part {number}/{len(parts)}")
        script = join_script(f"{REMOTE}/parts", REMOTE, [checksum(part) for part in parts])
        output = execute(script)
        if f"unpacked {len(parts)} parts" not in output:
            raise ColabError(f"The upload is not complete: {output.strip()[-800:]}")


def start(arguments: list[str]) -> None:
    """Start the training in the background, so that it survives a lost connection."""
    command = ["python", "-m", "hafiza.training.run", "--data-dir", "data", "--output", "run"]
    execute(f"""
import os, subprocess
log = open("{REMOTE}/train.log", "w")
process = subprocess.Popen(
    {command + arguments!r}, cwd="{REMOTE}", stdout=log, stderr=subprocess.STDOUT,
    env=os.environ | {{"PYTHONPATH": "{REMOTE}/src"}}, start_new_session=True,
)
open("{REMOTE}/train.pid", "w").write(str(process.pid))
""")


def read_state() -> dict:
    """Return whether the training was started, is alive or is finished, and its progress."""
    state = ask(f"""
import json, os, pathlib
root = pathlib.Path("{REMOTE}")
read = lambda name: (root / name).read_text() if (root / name).exists() else ""
pid, log, progress = read("train.pid"), read("train.log"), read("run/progress.json")
def is_alive():
    try:
        # A finished process stays as a zombie until its parent collects it.
        return pathlib.Path(f"/proc/{{pid}}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False
answer = {{
    "started": bool(pid),
    "alive": bool(pid) and is_alive(),
    "finished": log.rstrip().endswith("done"),
    "progress": json.loads(progress) if progress else None,
    "log": log[-3000:],
}}
""")
    if not isinstance(state, dict):
        raise ColabError(f"Unexpected answer from Colab: {state}")
    return state


def fetch(output: Path) -> list[str]:
    """Download the results and the trained models, and check every file."""
    remote = ask(f"""
import hashlib, pathlib
answer = {{
    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(pathlib.Path("{REMOTE}/run").iterdir())
    if path.suffix in (".json", ".csv", ".pt")
}}
""")
    output.mkdir(parents=True, exist_ok=True)

    def download(name: str) -> None:
        for _ in range(ATTEMPTS):
            retry("download", "-s", SESSION, f"{REMOTE}/run/{name}", str(output / name))
            if checksum(output / name) == remote[name]:
                return
        raise ColabError(f"{name} arrived damaged")

    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(download, name) for name in remote]
        for job in tqdm(as_completed(jobs), total=len(jobs), desc="Downloading", unit="file"):
            job.result()
    return sorted(remote)
