"""Download and prepare pretraining datasets on Google Colab with one command.

Usage: python scripts/data/prepare_pretrain.py

Downloads Precision Aging Network (ds007522) and Dallas Lifespan Brain Study (ds004856)
on Colab, aligns them to the Radiata template, and downloads only the processed crops and
3 mm whole brains into data/pretrain.

    --stop     closes the session without waiting
"""

from pathlib import Path

from hafiza.data.pretrain import DEFAULT_PRETRAIN_OUTPUT, summarize_pretrain
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job
from hafiza.remote.prepare import PACKAGES, confirm_replacing

SESSION = Session("hafiza-prepare-pretrain")


def make_job() -> Job:
    """Describe the pretraining data preparation job on Colab."""
    return Job(
        session=SESSION,
        module="hafiza.data.pretrain",
        results=DEFAULT_PRETRAIN_OUTPUT.as_posix(),
        arguments=["--all-cores"],
        packages=PACKAGES,
    )


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PRETRAIN_OUTPUT)
    options = parser.parse_args()
    if not options.stop and not confirm_replacing(options.output):
        print("Vazgeçildi, eski ön eğitim verisi duruyor")
        return

    def action() -> None:
        make_job().run(options.output, options.gpu)
        print(f"Pretraining data is ready:\n{summarize_pretrain(options.output)}")

    execute(SESSION, options.stop, action)
