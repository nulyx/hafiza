"""Average the heatmaps of all people, to show where a model usually looks.

This runs on Google Colab, started by scripts/test/make_gifs.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hafiza.data.folds import N_FOLDS, split_scans
from hafiza.data.region import REGIONS, Region
from hafiza.evaluation.metrics import person_weights
from hafiza.explain.gradcam import explain_together, load_model
from hafiza.progress import tqdm


def average_heat(run: Path, data_dir: Path, region: Region) -> np.ndarray:
    """Return a map between 0 and 1 in which every person counts equally.

    Every scan is explained by the models that have never seen the person.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans = pd.read_csv(data_dir / "scans.csv")
    images = np.load(data_dir / region.file, mmap_mode="r")
    weights = pd.Series(person_weights(scans["person_id"]), index=scans.index)
    total = 0.0
    with tqdm(total=len(scans), desc=f"Heatmaps {region.name}", unit="scan") as bar:
        for fold in range(N_FOLDS):
            paths = sorted(run.glob(f"fold{fold}_seed*.pt"))
            if not paths:
                raise FileNotFoundError(f"No checkpoints found for fold {fold} in {run}")
            models = [load_model(path, device) for path in paths]
            for number in split_scans(scans, fold)[2].index:
                heat = explain_together(models, region.pad(images[number]))[1]
                total = total + weights[number] * heat
                bar.update()
    peak = max(float(np.max(total)), 1e-12)
    return (total / peak).astype(np.float32)


def main() -> None:
    """Explain every model in the models folder, which has one folder per region."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("heat"))
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    for name, region in REGIONS.items():
        if (options.models / name).is_dir():
            heat = average_heat(options.models / name, options.data_dir, region)
            np.save(options.output / f"{name}.npy", heat)
