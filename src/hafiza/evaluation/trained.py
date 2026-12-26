"""Test trained models on people that they have never seen.

This runs on Google Colab, started by the scripts in scripts/test.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hafiza.baseline.run import evaluate_models
from hafiza.data.folds import N_FOLDS, split_scans
from hafiza.data.region import REGIONS, Region
from hafiza.evaluation.metrics import evaluate_scans, summarize
from hafiza.evaluation.runs import BASELINE, BASELINE_FILE
from hafiza.explain.gradcam import load_model
from hafiza.progress import tqdm
from hafiza.training.fold import predict
from hafiza.training.run import load_data


def evaluate_run(run: Path, data_dir: Path, region: Region) -> dict:
    """Test every model on its own test fold, and all models together on the external scans."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans, images = load_data(data_dir, "", region, device)
    external, external_images = load_data(data_dir, "external_", region, device)
    predictions, external_probabilities, metrics = [], [], []
    for fold in tqdm(range(N_FOLDS), desc=f"Testing {region.name}", unit="fold"):
        test = split_scans(scans, fold)[2]
        probabilities = []
        for path in sorted(run.glob(f"fold{fold}_seed*.pt")):
            model, mean, std = load_model(path)
            model.to(device)
            for part, results in (
                (images[test.index.to_numpy(copy=True)], probabilities),
                (external_images, external_probabilities),
            ):
                logits = predict(model, (part.float() - mean) / std)
                results.append(logits.sigmoid().cpu().numpy())
        part = test.assign(probability=np.mean(probabilities, axis=0))
        predictions.append(part)
        metrics.append({"fold": fold} | evaluate_scans(part))
    external = external.assign(probability=np.mean(external_probabilities, axis=0))
    return summarize(pd.concat(predictions), external, metrics)


def main() -> None:
    """Test everything in the models folder, which has one folder per model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("test"))
    options = parser.parse_args()
    results = {}
    baseline = options.models / BASELINE / BASELINE_FILE
    if baseline.is_file():
        print("Testing the baseline", flush=True)
        results[BASELINE] = evaluate_models(json.loads(baseline.read_text()), options.data_dir)
    for name, region in REGIONS.items():
        if (options.models / name).is_dir():
            results[name] = evaluate_run(options.models / name, options.data_dir, region)
    options.output.mkdir(parents=True, exist_ok=True)
    (options.output / "results.json").write_text(json.dumps(results, indent=2))
