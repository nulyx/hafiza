"""Download and prepare all datasets on Google Colab with one command.

Usage: python -m hafiza.remote.prepare

Opens a Colab session with a graphics card, downloads and processes the scans there, saves
only the finished data on this computer and closes the session. If the connection is lost or
you press Ctrl+C, the work goes on. Run the same command again to keep following it.

    python -m hafiza.remote.prepare --stop     closes the session without waiting
"""

from pathlib import Path

from hafiza.data.prepare import DEFAULT_OUTPUT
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


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args()

    def action() -> None:
        make_job().run(options.output, options.gpu)
        print("The data is ready. Next step: python -m hafiza.remote.train")

    execute(SESSION, options.stop, action)


if __name__ == "__main__":
    main()
