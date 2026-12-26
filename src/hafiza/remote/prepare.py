"""Download and prepare all datasets on Google Colab with one command.

Usage: python scripts/data/prepare_data.py

Opens a Colab session with a graphics card, downloads and processes the scans there, saves
only the finished data on this computer and closes the session. If the connection is lost or
you press Ctrl+C, the work goes on. Run the same command again to keep following it.

    --stop     closes the session without waiting
"""

from pathlib import Path

from hafiza.data.prepare import DEFAULT_OUTPUT, refresh_tables, summarize
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job

SESSION = Session("hafiza-prepare")
# Colab has the other packages already.
PACKAGES = ("deepbet>=1.0.2", "SimpleITK>=2.5", "nibabel>=5.3")


def make_job() -> Job:
    """Describe the work on Colab."""
    return Job(
        session=SESSION,
        module="hafiza.data.download",
        results=DEFAULT_OUTPUT.as_posix(),
        arguments=["--all-cores"],
        packages=PACKAGES,
    )


def confirm_replacing(output: Path) -> bool:
    """Warn if there is prepared data already, and ask whether to make it again."""
    if not (output / "scans.csv").is_file():
        return True
    print(f"UYARI: İşlenmiş veri zaten var: {output}")
    print("Devam edersen veri Colab'da baştan işlenir ve eskisi silinip yerine yenisi konur.")
    try:
        answer = input("Devam edilsin mi? (e/h): ")
    except EOFError:
        return False
    return answer.strip().lower() in ("e", "evet")


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--only-tables",
        action="store_true",
        help="keep the images and only search for repeated people again, on this computer",
    )
    options = parser.parse_args()
    if options.only_tables:
        refresh_tables(options.output)
        print(summarize(options.output))
        return
    if not options.stop and not confirm_replacing(options.output):
        print("Vazgeçildi, eski veri duruyor")
        return

    def action() -> None:
        make_job().run(options.output, options.gpu)
        print("The data is ready")

    execute(SESSION, options.stop, action)
