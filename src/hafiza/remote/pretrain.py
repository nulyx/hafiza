"""Pretrain HippocampusNet on healthy brain-age regression on Google Colab.

Usage: python scripts/train/pretrain_hippocampus.py or python scripts/train/pretrain_brain.py

    --stop     closes the session without waiting
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from hafiza.data.pretrain import DEFAULT_PRETRAIN_OUTPUT
from hafiza.data.region import Region
from hafiza.evaluation.runs import RUNS
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job
from hafiza.training.pretrain import PRETRAIN_FILE, PretrainConfig

PRETRAIN_COLUMNS = ("person_id", "cohort", "age")


def pretrain_folder(region: Region) -> str:
    """Return the runs subfolder name for a region's age-pretrained models."""
    return f"pretrain_{region.name}"


def newest_pretrained(region: Region, folder: Path = RUNS) -> Path:
    """Return the newest saved pretrained checkpoint (model.pt) for `region`."""
    candidates = [
        run / PRETRAIN_FILE
        for run in sorted((folder / pretrain_folder(region)).glob("2*"), reverse=True)
        if (run / PRETRAIN_FILE).is_file()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No pretrained {region.name} model found. Run: "
            f"python scripts/train/pretrain_{region.name}.py"
        )
    return candidates[0]


def make_job(data_dir: Path, epochs: int, region: Region, seed: int = 0) -> Job:
    """Describe the age-regression pretraining job on Colab."""
    return Job(
        session=Session(f"hafiza-pretrain-{region.name}"),
        module="hafiza.training.pretrain",
        results="run",
        arguments=[
            *("--data-dir", "data", "--output", "run"),
            *("--epochs", str(epochs), "--region", region.name, "--seed", str(seed)),
        ],
        data_dir=data_dir,
        images=(region.file,),
        columns=PRETRAIN_COLUMNS,
    )


def main(region: Region) -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PRETRAIN_OUTPUT)
    parser.add_argument("--output", type=Path, help="default: a new folder in data/runs")
    parser.add_argument("--epochs", type=int, default=PretrainConfig.epochs)
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    if not options.stop and not (options.data_dir / "scans.csv").is_file():
        sys.exit(
            "Pretraining data is not ready. Run this first: python scripts/data/prepare_pretrain.py"
        )
    output = options.output or RUNS / pretrain_folder(region) / datetime.now().strftime(
        "%Y-%m-%d-%H%M"
    )
    job = make_job(options.data_dir, options.epochs, region, options.seed)

    def action() -> None:
        job.run(output, options.gpu)
        results = json.loads((output / "results.json").read_text())
        print(
            f"Pretrained {region.name}: val MAE {results['val_mae_years']:.2f} years, "
            f"R² {results['val_r2']:.3f} (best epoch {results['best_epoch'] + 1})"
        )
        print(f"Saved to {output}")

    execute(job.session, options.stop, action)
