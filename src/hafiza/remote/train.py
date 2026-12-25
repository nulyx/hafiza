"""Train on Google Colab with one command.

Usage: python -m hafiza.remote.train

Opens a Colab session, uploads the data in small parts, trains, downloads the models and
closes the session. If the connection is lost or you press Ctrl+C, the training goes on.
Run the same command again to keep following it.

    python -m hafiza.remote.train --stop     closes the session without waiting
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from hafiza.baseline.run import evaluate
from hafiza.evaluation.report import compare
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job
from hafiza.training.fold import Config

SESSION = Session("hafiza")


def make_job(data_dir: Path, epochs: int, seeds: int) -> Job:
    """Describe the work on Colab."""
    return Job(
        session=SESSION,
        module="hafiza.training.run",
        results="run",
        arguments=[
            *("--data-dir", "data", "--output", "run"),
            *("--epochs", str(epochs), "--seeds", str(seeds)),
        ],
        data_dir=data_dir,
    )


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, help="default: a new folder in data/runs")
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--seeds", type=int, default=1, help="models per fold")
    options = parser.parse_args()
    if not options.stop and not (options.data_dir / "external_scans.csv").is_file():
        sys.exit("The data is not ready. Run this first: python -m hafiza.remote.prepare")
    output = options.output or Path("data/runs") / datetime.now().strftime("%Y-%m-%d-%H%M")

    def action() -> None:
        make_job(options.data_dir, options.epochs, options.seeds).run(output, options.gpu)
        results = json.loads((output / "results.json").read_text())
        print(compare(results, evaluate(options.data_dir)))

    execute(SESSION, options.stop, action)


if __name__ == "__main__":
    main()
