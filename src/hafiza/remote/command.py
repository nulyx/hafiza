"""The parts that all Colab commands have in common."""

import argparse
import sys
from collections.abc import Callable

from hafiza.remote.colab import ColabError, Session
from hafiza.remote.job import JobError


def make_parser(description: str) -> argparse.ArgumentParser:
    """Return a parser with the options of every Colab command."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gpu", default="T4", help="graphics card of the Colab machine")
    parser.add_argument("--stop", action="store_true", help="close the session and exit")
    return parser


def execute(session: Session, stop: bool, action: Callable[[], None]) -> None:
    """Run the action, or close the session, and explain errors in plain words."""
    try:
        if stop:
            session.close()
            print("The Colab session is closed")
        else:
            action()
    except KeyboardInterrupt:
        sys.exit(
            "\nStopped following. If the work on Colab had started, it goes on and uses compute "
            "units.\nRun the same command again to follow it, or add --stop to close it."
        )
    except JobError as error:
        sys.exit(f"\n{error}\n\nThe Colab session is closed.")
    except ColabError as error:
        sys.exit(
            f"\n{error}\n\nIf you are not signed in, run this once: .venv/bin/colab sessions\n"
            "If the work on Colab had started, run the same command again to follow it."
        )
