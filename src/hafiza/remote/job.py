"""Run a program of this package on Colab from opening the machine to closing it."""

import shlex
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from hafiza.data.region import HIPPOCAMPUS
from hafiza.progress import FILE_VARIABLE, tqdm
from hafiza.remote.bundle import SENT_COLUMNS, pack_source
from hafiza.remote.colab import ColabError, Session
from hafiza.remote.transfer import fetch, send

REMOTE = "/content/hafiza"
POLL_SECONDS = 5
# Give up following after this many failed checks in a row. The job itself goes on.
MAX_FAILED_CHECKS = 12


class JobError(RuntimeError):
    """The program on Colab stopped with an error."""


@dataclass(frozen=True)
class Job:
    """Which module's main function to run on Colab, and which remote folder holds the results."""

    session: Session
    module: str
    results: str
    arguments: list[str] = field(default_factory=list)
    packages: tuple[str, ...] = ()
    data_dir: Path | None = None
    images: tuple[str, ...] = (HIPPOCAMPUS.file,)
    columns: tuple[str, ...] = SENT_COLUMNS
    files: dict[str, Path] = field(default_factory=dict)

    def start(self) -> None:
        """Start the program in the background, so that it survives a lost connection."""
        command = shlex.join(
            ["python", "-c", f"from {self.module} import main; main()", *self.arguments]
        )
        if self.packages:
            install = f"python -m pip install -q {' '.join(map(repr, self.packages))}"
            command = f"echo Installing packages && {install} && {command}"
        # Asking twice must not start the program twice.
        wrapped = f"{command}; echo $? > exit_code.part && mv exit_code.part exit_code"
        self.session.ask(f"""
import os, pathlib, subprocess
root = pathlib.Path("{REMOTE}")
if not (root / "pid").exists():
    with open(root / "output.txt", "w") as out, open(root / "errors.txt", "w") as err:
        process = subprocess.Popen(
            ["bash", "-c", {wrapped!r}], cwd=root, start_new_session=True,
            stdout=out, stderr=err,
            env=os.environ | {{
                "PYTHONPATH": "{REMOTE}/src", "PYTHONUNBUFFERED": "1",
                "{FILE_VARIABLE}": "{REMOTE}/progress.json",
            }},
        )
    (root / "pid").write_text(str(process.pid))
answer = True
""")

    def read_state(self, seen: int = 0) -> dict:
        """Return the progress of the program and its output after the first `seen` letters."""
        state = self.session.ask(f"""
import json, pathlib
root = pathlib.Path("{REMOTE}")
read = lambda name: (root / name).read_text(errors="replace") if (root / name).exists() else ""
def is_alive(pid):
    try:
        # A finished process stays as a zombie until its parent collects it.
        return pathlib.Path(f"/proc/{{pid}}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False
pid = read("pid")
alive = bool(pid) and is_alive(pid)
answer = {{
    "started": bool(pid), "alive": alive, "exit_code": read("exit_code").strip(),
    "bars": json.loads(read("progress.json") or "[]"),
    "output": read("output.txt")[{seen}:], "errors": read("errors.txt")[-3000:],
}}
""")
        if not isinstance(state, dict):
            raise ColabError(f"Unexpected answer from Colab: {state}")
        return state

    def is_started(self) -> bool:
        """Tell whether an earlier call has already started the program."""
        return self.session.exists() and self.read_state()["started"]

    def begin(self, gpu: str) -> None:
        """Open a session if needed, send the code and the data and start the program."""
        if not self.session.exists():
            print(f"Opening a Colab session with a {gpu} graphics card")
            self.session.open(gpu)
        try:
            with tempfile.TemporaryDirectory() as folder:
                archive = Path(folder) / "archive"
                pack_source(archive, self.data_dir, self.images, self.columns, self.files)
                send(self.session, archive, REMOTE)
            self.start()
        except BaseException:
            # Nothing is lost yet, so do not keep paying for the machine.
            print("Could not start on Colab, closing the session")
            self.session.close()
            raise

    def follow(self) -> None:
        """Show the output and the progress bars of the program until it is finished."""
        seen, failed = 0, 0
        bars: list[tqdm] = []
        try:
            while True:
                try:
                    state = self.read_state(seen)
                    failed = 0
                except ColabError:
                    failed += 1
                    if failed == MAX_FAILED_CHECKS:
                        raise
                    time.sleep(POLL_SECONDS)
                    continue
                if state["output"]:
                    tqdm.write(state["output"], end="")
                    seen += len(state["output"])
                _show(state["bars"], bars)
                if state["exit_code"] == "0":
                    return
                if state["exit_code"] or not state["alive"]:
                    raise JobError(f"The program on Colab stopped:\n{state['errors']}")
                time.sleep(POLL_SECONDS)
        finally:
            for bar in bars:
                bar.close()

    def run(self, output: Path, gpu: str) -> list[str]:
        """Run all steps and return the names of the files that were saved."""
        if self.is_started():
            print("Found a run that has already started, following it")
        else:
            self.begin(gpu)
        try:
            self.follow()
        except JobError:
            self.session.close()
            raise
        names = fetch(self.session, REMOTE, self.results, output)
        # Only close after all files are here, otherwise the results would be lost.
        self.session.close()
        print(f"{len(names)} files saved to {output}, the Colab session is closed\n")
        return names


def _show(states: list[dict], bars: list[tqdm]) -> None:
    """Draw the same bars that the program on Colab shows."""
    for number, state in enumerate(states):
        if number == len(bars):
            # The next step has started, so the earlier bars are complete.
            for bar in bars:
                bar.close()
            keys = ("total", "unit", "unit_scale")
            bars.append(tqdm(desc=state["title"], **{key: state[key] for key in keys}))
        bar = bars[number]
        if bar.disable:
            continue
        bar.total = state["total"]
        bar.set_description_str(state["title"], refresh=False)
        bar.set_postfix_str(state["note"], refresh=False)
        bar.update(state["done"] - bar.n)
        bar.refresh()
