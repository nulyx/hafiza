"""Open a scan and the places that decided the answer as two 3D views in the browser.

Usage: python scripts/test/view_hippocampus.py or python scripts/test/view_brain.py
    --scan 12      show this scan instead of a random one
    --label AD     choose a random scan of this group (AD or CN)
    --external     use the hospital that was never part of the training
"""

import argparse
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

from hafiza.data.folds import N_FOLDS
from hafiza.data.prepare import DEFAULT_OUTPUT, EXTERNAL
from hafiza.data.region import Region
from hafiza.explain.figure import draw, save
from hafiza.explain.gradcam import explain_with_all

RUNS = Path("data/runs")
OUTPUT = Path("data/views")
NAMES = {"AD": "Alzheimer (AD)", "CN": "Sağlıklı (CN)"}


def newest_run(runs: Path) -> Path:
    """Return the latest complete training. Folder names start with the date."""
    found = [
        folder
        for folder in sorted(runs.glob("2*"))
        if folder.is_dir()
        and all(any(folder.glob(f"fold{fold}_seed*.pt")) for fold in range(N_FOLDS))
    ]
    if not found:
        raise FileNotFoundError(f"No complete trained models in {runs}")
    return found[-1]


def choose_scan(scans: pd.DataFrame, number: int | None, label: str | None) -> int:
    """Return the given row, or a random one of the wanted group."""
    if number is not None:
        if number not in scans.index:
            raise ValueError(f"--scan must be between 0 and {len(scans) - 1}")
        return number
    rows = scans.index if label is None else scans.index[scans["label"] == label]
    return int(np.random.default_rng().choice(rows))


def find_models(run: Path, scan: pd.Series) -> list[Path]:
    """Return the models that have never seen this person."""
    pattern = f"fold{int(scan['fold'])}_seed*.pt" if "fold" in scan else "fold*_seed*.pt"
    return sorted(run.glob(pattern))


def make_title(scan: pd.Series, probability: float) -> str:
    """Describe the answer of the model and the real label."""
    answer = "AD" if probability >= 0.5 else "CN"
    share = max(probability, 1 - probability)
    result = "doğru" if answer == scan["label"] else "yanlış"
    return (
        f"<b>Modelin cevabı: {NAMES[answer]}</b>, %{100 * share:.0f}"
        f"<br>Gerçek: {NAMES[scan['label']]} ({result})"
    )


def main(region: Region) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scan", type=int)
    parser.add_argument("--label", choices=list(NAMES))
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--run", type=Path, help="default: the newest training")
    options = parser.parse_args()

    try:
        run = options.run or newest_run(RUNS / region.name)
    except FileNotFoundError:
        raise SystemExit(
            "There is no trained model yet. Run this first: "
            f"python scripts/train/train_{region.name}.py"
        ) from None
    prefix = EXTERNAL if options.external else ""
    scans = pd.read_csv(DEFAULT_OUTPUT / f"{prefix}scans.csv")
    number = choose_scan(scans, options.scan, options.label)
    scan = scans.loc[number]
    images = np.load(DEFAULT_OUTPUT / f"{prefix}{region.file}", mmap_mode="r")
    crop = region.pad(images[number])
    models = find_models(run, scan)
    probability, heat = explain_with_all(models, crop)
    path = OUTPUT / region.name / f"{prefix}scan{number}.html"
    save(draw(crop, heat, make_title(scan, probability), region), path)
    print(f"Scan {number}: AD probability {probability:.2f}, real label {scan['label']}")
    print(f"Saved to {path}")
    webbrowser.open(path.resolve().as_uri())
