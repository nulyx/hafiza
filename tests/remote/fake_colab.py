"""A stand-in for the Colab tool that uses a local folder as the remote machine."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(os.environ["FAKE_COLAB"])
command, *arguments = sys.argv[1:]
with (root / "calls.txt").open("a") as calls:
    calls.write(command + "\n")
is_open = (root / "open").exists()
if command == "sessions":
    name = (root / "open").read_text() if is_open else ""
    print(f"[{name}] machine | Hardware: T4" if is_open else "[colab] No active sessions found")
elif command == "new":
    (root / "open").write_text(arguments[arguments.index("-s") + 1])
elif not is_open:
    sys.exit("session not found")
elif command == "stop":
    (root / "open").unlink()
elif command == "exec":
    result = subprocess.run([sys.executable, "-"], input=sys.stdin.read(), text=True)
    sys.exit(result.returncode)
elif command in ("upload", "download"):
    failure = root / f"fail_{command}"
    if failure.exists():
        failure.unlink()
        sys.exit("connection lost")
    shutil.copy(arguments[-2], arguments[-1])
