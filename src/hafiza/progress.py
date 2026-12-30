"""A progress bar that can also be followed from another computer."""

import json
import os
import time
from pathlib import Path
from threading import Lock

from tqdm import tqdm as _tqdm

# If this environment variable is set, the state of all bars is written to that file.
FILE_VARIABLE = "HAFIZA_PROGRESS"
SECONDS_BETWEEN_WRITES = 0.5


class tqdm(_tqdm):
    """Work like the normal tqdm, and share the state of the bar if a file is given."""

    _states: list[dict] = []
    _last_write = 0.0
    _share_lock = Lock()

    def display(self, msg: str | None = None, pos: int | None = None) -> bool:
        if msg is None and os.environ.get(FILE_VARIABLE):
            self._share(Path(os.environ[FILE_VARIABLE]))
        return super().display(msg, pos)

    def _share(self, path: Path) -> None:
        with tqdm._share_lock:
            if not hasattr(self, "_state"):
                self._state = {}
                tqdm._states.append(self._state)
            self._state.update(
                title=self.desc,
                done=self.n,
                total=self.total,
                unit=self.unit,
                unit_scale=self.unit_scale,
                note=self.postfix or "",
            )
            # A bar that is being closed is shown one last time and must not be skipped.
            if self.disable or time.monotonic() - tqdm._last_write > SECONDS_BETWEEN_WRITES:
                tqdm._last_write = time.monotonic()
                # Replacing the file in one step means that nobody can read a half-written one.
                partial = path.with_suffix(".part")
                partial.write_text(json.dumps(tqdm._states))
                partial.replace(path)
