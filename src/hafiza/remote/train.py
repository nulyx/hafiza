"""Train on Google Colab with one command.

Usage: python scripts/train/train_hippocampus.py or python scripts/train/train_brain.py

Opens a Colab session, uploads the data in small parts, trains, downloads the models and
closes the session. If the connection is lost or you press Ctrl+C, the training goes on.
Run the same command again to keep following it.

    --pretrained auto   fine-tune from the newest age-pretrained model of this region
    --pretrained PATH   fine-tune from a specific pretrained checkpoint or folder
    --stop              closes the session without waiting
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from hafiza.baseline.run import evaluate
from hafiza.data.region import Region
from hafiza.evaluation.report import compare
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job
from hafiza.remote.pretrain import newest_pretrained
from hafiza.training.fold import Config
from hafiza.training.pretrain import PRETRAIN_FILE

RUNS = Path("data/runs")


def resolve_pretrained(value: str | None, region: Region, folder: Path = RUNS) -> Path | None:
    """Resolve `None`, `'auto'`, a pretrain folder, or a checkpoint file path."""
    if not value:
        return None
    if value == "auto":
        return newest_pretrained(region, folder)
    path = Path(value)
    if path.is_dir():
        path = path / PRETRAIN_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")
    return path


def make_job(
    data_dir: Path,
    epochs: int,
    seeds: int,
    region: Region,
    pretrained: Path | None = None,
) -> Job:
    """Describe the work on Colab."""
    arguments = [
        *("--data-dir", "data", "--output", "run"),
        *("--epochs", str(epochs), "--seeds", str(seeds)),
        *("--region", region.name),
    ]
    files: dict[str, Path] = {}
    if pretrained is not None:
        files["pretrained.pt"] = pretrained
        arguments.extend(["--pretrained", "pretrained.pt"])
    return Job(
        # Each region has its own session, so one training is never mistaken for the other.
        session=Session(f"hafiza-{region.name}"),
        module="hafiza.training.run",
        results="run",
        arguments=arguments,
        data_dir=data_dir,
        images=(region.file,),
        files=files,
    )


def main(region: Region) -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, help="default: a new folder in data/runs")
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--seeds", type=int, default=1, help="models per fold")
    parser.add_argument(
        "--pretrained",
        help="path to a pretrained model.pt, a pretrain folder, or 'auto' for the newest one",
    )
    options = parser.parse_args()
    if not options.stop and not (options.data_dir / "external_scans.csv").is_file():
        sys.exit("The data is not ready. Run this first: python scripts/data/prepare_data.py")
    pretrained = None
    if not options.stop and options.pretrained:
        try:
            pretrained = resolve_pretrained(options.pretrained, region)
        except FileNotFoundError as error:
            sys.exit(str(error))
    output = options.output or RUNS / region.name / datetime.now().strftime("%Y-%m-%d-%H%M")
    job = make_job(options.data_dir, options.epochs, options.seeds, region, pretrained=pretrained)

    def action() -> None:
        job.run(output, options.gpu)
        results = json.loads((output / "results.json").read_text())
        print(compare({"baseline": evaluate(options.data_dir), region.name: results}))

    execute(job.session, options.stop, action)
