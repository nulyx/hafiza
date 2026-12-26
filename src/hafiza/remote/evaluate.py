"""Test the baseline and the newest trained models on Google Colab.

Usage: python scripts/test_all.py

Sends the data and the models to Colab, tests them there on people that they have never
seen, shows one table and closes the session. A model that is not trained yet is left out.

    --stop     closes the session without waiting
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from hafiza.baseline.features import COLUMNS as BASELINE_COLUMNS
from hafiza.data.folds import N_FOLDS
from hafiza.data.region import HIPPOCAMPUS, REGIONS
from hafiza.evaluation.report import compare
from hafiza.remote.bundle import SENT_COLUMNS
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job

RUNS = Path("data/runs")


def find_runs(folder: Path) -> dict[str, Path]:
    """Return the newest complete training of every region that has one."""
    found = {}
    for name in REGIONS:
        for run in sorted((folder / name).glob("2*"), reverse=True):
            if all(any(run.glob(f"fold{fold}_seed*.pt")) for fold in range(N_FOLDS)):
                found[name] = run
                break
    return found


def fits_the_data(run: Path, scans: pd.DataFrame) -> bool:
    """Tell whether people are still in the same folds as when the models were trained.

    Otherwise a model could be tested on people from its own training.
    """
    columns = ["person_id", "label", "fold"]
    trained = pd.read_csv(run / "predictions.csv").set_index("row").sort_index()[columns]
    return trained.reset_index(drop=True).equals(scans[columns].reset_index(drop=True))


def make_job(data_dir: Path, runs: dict[str, Path]) -> Job:
    """Describe the work on Colab."""
    return Job(
        session=Session("hafiza-test"),
        module="hafiza.evaluation.trained",
        results="test",
        arguments=["--data-dir", "data", "--models", "models", "--output", "test"],
        data_dir=data_dir,
        # The baseline always reads the hippocampus box.
        images=tuple({HIPPOCAMPUS.file, *(REGIONS[name].file for name in runs)}),
        columns=(*SENT_COLUMNS, *BASELINE_COLUMNS),
        files={
            f"models/{name}/{path.name}": path
            for name, run in runs.items()
            for path in sorted(run.glob("fold*_seed*.pt"))
        },
    )


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, help="default: a new folder in data/runs/test")
    options = parser.parse_args()
    runs = {}
    if not options.stop:
        if not (options.data_dir / "external_scans.csv").is_file():
            sys.exit("The data is not ready. Run this first: python scripts/prepare_data.py")
        runs = find_runs(RUNS)
        scans = pd.read_csv(options.data_dir / "scans.csv")
        for name in REGIONS:
            if name not in runs:
                print(f"{name}: not trained yet, left out (python scripts/train_{name}.py)")
            elif not fits_the_data(runs[name], scans):
                sys.exit(
                    f"{runs[name]} was trained on different data, so the test would not be fair.\n"
                    f"Train again first: python scripts/train_{name}.py"
                )
            else:
                print(f"{name}: {runs[name]}")
    output = options.output or RUNS / "test" / datetime.now().strftime("%Y-%m-%d-%H%M")
    job = make_job(options.data_dir, runs)

    def action() -> None:
        job.run(output, options.gpu)
        print(compare(json.loads((output / "results.json").read_text())))

    execute(job.session, options.stop, action)
