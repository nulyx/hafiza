"""Test the newest trained models on Google Colab.

Usage: python scripts/test/test_all.py, test_hippocampus.py or test_brain.py

Sends the data and the models to Colab, tests them there on people that they have never
seen, shows one table and closes the session. A model that is not trained yet is left out.

    --stop     closes the session without waiting
"""

import json
from datetime import datetime
from pathlib import Path

from hafiza.baseline.features import COLUMNS as BASELINE_COLUMNS
from hafiza.data.region import HIPPOCAMPUS, REGIONS
from hafiza.evaluation.report import compare
from hafiza.evaluation.runs import BASELINE, RUNS, choose_runs, model_files
from hafiza.remote.bundle import SENT_COLUMNS
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job


def make_job(title: str, data_dir: Path, runs: dict[str, Path]) -> Job:
    """Describe the work on Colab."""
    return Job(
        session=Session(f"hafiza-test-{title}"),
        module="hafiza.evaluation.trained",
        results="test",
        arguments=["--data-dir", "data", "--models", "models", "--output", "test"],
        data_dir=data_dir,
        # The baseline reads the hippocampus box, and is the only one that needs age and sex.
        images=tuple({REGIONS.get(name, HIPPOCAMPUS).file for name in runs}),
        columns=(*SENT_COLUMNS, *(BASELINE_COLUMNS if BASELINE in runs else ())),
        files={
            f"models/{name}/{path.name}": path
            for name, run in runs.items()
            for path in model_files(name, run)
        },
    )


def main(title: str, names: tuple[str, ...]) -> None:
    """Test the given models. The title keeps different tests apart."""
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, help="default: a new folder in data/runs/test")
    options = parser.parse_args()
    runs = {} if options.stop else choose_runs(options.data_dir, names)
    output = options.output or RUNS / "test" / title / datetime.now().strftime("%Y-%m-%d-%H%M")
    job = make_job(title, options.data_dir, runs)

    def action() -> None:
        job.run(output, options.gpu)
        print(compare(json.loads((output / "results.json").read_text())))

    execute(job.session, options.stop, action)
