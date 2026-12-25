"""Talk to a Google Colab machine with the official command line tool."""

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class Session:
    """A Colab machine that is known by its name."""

    name: str

    def exists(self) -> bool:
        """Tell whether the session is open."""
        return f"[{self.name}]" in colab("sessions", timeout=120)

    def open(self, gpu: str) -> None:
        """Open the session with the given graphics card."""
        colab("new", "-s", self.name, "--gpu", gpu)

    def close(self) -> None:
        """Close the session, so that it does not use up any more compute units."""
        retry("stop", "-s", self.name)

    def ask(self, code: str, seconds: int = 60) -> object:
        """Run code that stores its result in `answer`, and return that result."""
        script = f"{code}\nimport json\nprint({MARK!r} + json.dumps(answer))\n"
        limit = ("--timeout", str(seconds))
        output = retry("exec", "-s", self.name, *limit, code=script, timeout=seconds + 60)
        for line in output.splitlines():
            if MARK in line:
                return json.loads(line.split(MARK, 1)[1])
        raise ColabError(f"Unexpected answer from Colab: {output.strip()[-800:]}")

    def upload(self, path: Path, remote: str) -> None:
        """Upload one small file."""
        retry("upload", "-s", self.name, str(path), remote)

    def download(self, remote: str, path: Path) -> None:
        """Download one small file."""
        retry("download", "-s", self.name, remote, str(path))
