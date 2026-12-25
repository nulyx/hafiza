"""Train on Google Colab with one command.

Usage: python -m hafiza.remote.train

Opens a Colab session, uploads the data in small parts, trains, downloads the models and
closes the session. If the connection is lost or you press Ctrl+C, the training goes on.
Run the same command again to keep following it.

    python -m hafiza.remote.train --stop     closes the session without waiting
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from hafiza.baseline.run import evaluate
from hafiza.evaluation.report import compare
from hafiza.remote import colab
from hafiza.remote.colab import ColabError
from hafiza.training.fold import Config

POLL_SECONDS = 10
# Give up following after this many failed checks in a row. The training itself goes on.
MAX_FAILED_CHECKS = 12


def follow() -> None:
    """Show the progress of the training until it is finished."""
    failed = 0
    with tqdm(desc="Training", unit="epoch") as bar:
        while True:
            try:
                state = colab.read_state()
                failed = 0
            except ColabError:
                failed += 1
                if failed == MAX_FAILED_CHECKS:
                    raise
                time.sleep(POLL_SECONDS)
                continue
            if progress := state["progress"]:
                bar.total = progress["total"]
                bar.set_description(
                    f"Model {progress['model']}/{progress['models']}, "
                    f"epoch {progress['epoch']}/{progress['epochs']}",
                    refresh=False,
                )
                bar.set_postfix(
                    loss=f"{progress['loss']:.3f}", best=f"{progress['best']:.3f}", refresh=False
                )
                bar.update(progress["done"] - bar.n)
                bar.refresh()
            if state["finished"]:
                return
            if not state["alive"]:
                raise RuntimeError(f"The training stopped with an error:\n{state['log']}")
            time.sleep(POLL_SECONDS)


def begin(data_dir: Path, arguments: list[str], gpu: str) -> None:
    """Open a session if needed, send the data and start the training."""
    if not colab.session_exists():
        print(f"Opening a Colab session with a {gpu} graphics card")
        colab.open_session(gpu)
    try:
        colab.send(data_dir)
        colab.start(arguments)
    except BaseException:
        # Nothing is lost yet, so do not keep paying for the machine.
        print("Could not start the training, closing the session")
        colab.close_session()
        raise


def is_started() -> bool:
    """Tell whether an earlier call of this script has already started the training."""
    return colab.session_exists() and colab.read_state()["started"]


def train(data_dir: Path, output: Path, arguments: list[str], gpu: str) -> None:
    """Run all steps from opening the session to closing it."""
    if is_started():
        print("Found a training that is already running, following it")
    else:
        begin(data_dir, arguments, gpu)
    try:
        follow()
    except RuntimeError as error:
        if not isinstance(error, ColabError):
            colab.close_session()
        raise
    names = colab.fetch(output)
    # Only close after all files are here, otherwise the models would be lost.
    colab.close_session()
    print(f"{len(names)} files saved to {output}, the Colab session is closed\n")
    print(compare(json.loads((output / "results.json").read_text()), evaluate(data_dir)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, help="default: a new folder in data/runs")
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--seeds", type=int, default=1, help="models per fold")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--stop", action="store_true", help="close the session and exit")
    options = parser.parse_args()
    if options.stop:
        colab.close_session()
        print("The Colab session is closed")
        return
    if not (options.data_dir / "external_scans.csv").is_file():
        sys.exit("The data is not ready. Run this first: python -m hafiza.data.download")
    output = options.output or Path("data/runs") / datetime.now().strftime("%Y-%m-%d-%H%M")
    arguments = ["--epochs", str(options.epochs), "--seeds", str(options.seeds)]
    try:
        train(options.data_dir, output, arguments, options.gpu)
    except KeyboardInterrupt:
        sys.exit(
            "\nStopped following. If the training had started, it goes on and uses compute "
            "units.\nRun the same command again to follow it, or add --stop to close it."
        )
    except ColabError as error:
        sys.exit(
            f"\n{error}\n\nIf you are not signed in, run this once: .venv/bin/colab sessions\n"
            "If the training had started, run the same command again to follow it."
        )
    except RuntimeError as error:
        sys.exit(f"\n{error}\n\nThe Colab session is closed.")


if __name__ == "__main__":
    main()
