"""Find finished trainings and check that they can be tested fairly."""

from pathlib import Path

import pandas as pd

from hafiza.data.folds import N_FOLDS
from hafiza.data.region import REGIONS

RUNS = Path("data/runs")
BASELINE = "baseline"
BASELINE_FILE = "models.json"
MODELS = (BASELINE, *REGIONS)


def model_files(name: str, run: Path) -> list[Path]:
    """Return the files with the trained models, or nothing if the training is incomplete."""
    if name == BASELINE:
        return list(run.glob(BASELINE_FILE))
    folds = [sorted(run.glob(f"fold{fold}_seed*.pt")) for fold in range(N_FOLDS)]
    return [path for paths in folds for path in paths] if all(folds) else []


def find_runs(folder: Path = RUNS, names: tuple[str, ...] = MODELS) -> dict[str, Path]:
    """Return the newest complete training of every model that has one."""
    found = {}
    for name in names:
        for run in sorted((folder / name).glob("2*"), reverse=True):
            if model_files(name, run):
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


def choose_runs(data_dir: Path, names: tuple[str, ...] = MODELS, folder: Path = RUNS) -> dict:
    """Return the trainings to test. Models that are not trained yet are left out."""
    if not (data_dir / "external_scans.csv").is_file():
        raise SystemExit(
            "The data is not ready. Run this first: python scripts/data/prepare_data.py"
        )
    runs = find_runs(folder, names)
    scans = pd.read_csv(data_dir / "scans.csv")
    for name in names:
        script = f"python scripts/train/train_{name}.py"
        if name not in runs:
            print(f"{name}: not trained yet, left out ({script})")
        elif not fits_the_data(runs[name], scans):
            raise SystemExit(
                f"{runs[name]} was trained on different data, so the test would not be fair.\n"
                f"Train again first: {script}"
            )
        else:
            print(f"{name}: {runs[name]}")
    if not runs:
        raise SystemExit("There is no trained model to test")
    return runs
