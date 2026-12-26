"""Evaluate the baseline model on the same people as the CNN.

Usage: python scripts/train_baseline.py
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hafiza.baseline.features import ALL_FEATURES, DEMOGRAPHICS, build_features
from hafiza.data.folds import N_FOLDS, split_scans
from hafiza.evaluation.metrics import evaluate_scans, person_weights, summarize

DEFAULT_DATA = Path("data/processed")


def load_features(data_dir: Path, prefix: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a scan table and compute its features."""
    scans = pd.read_csv(data_dir / f"{prefix}scans.csv")
    crops = np.load(data_dir / f"{prefix}crops.npy", mmap_mode="r")
    return scans, build_features(scans, crops)


def cross_validate(
    scans: pd.DataFrame,
    features: pd.DataFrame,
    external: pd.DataFrame | None = None,
    external_features: pd.DataFrame | None = None,
) -> dict:
    """Train on the training folds and summarize the predictions for the test folds.

    The validation fold stays unused so that the CNN is trained on the same people.
    """
    predictions, external_probabilities, metrics = [], [], []
    for fold in range(N_FOLDS):
        train, _, test = split_scans(scans, fold)
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(
            features.loc[train.index],
            train["label"] == "AD",
            logisticregression__sample_weight=person_weights(train["person_id"]),
        )
        part = test.assign(probability=model.predict_proba(features.loc[test.index])[:, 1])
        predictions.append(part)
        metrics.append({"fold": fold} | evaluate_scans(part))
        if external is not None:
            external_probabilities.append(model.predict_proba(external_features)[:, 1])
    if external is not None:
        external = external.assign(probability=np.mean(external_probabilities, axis=0))
    return summarize(pd.concat(predictions), external, metrics)


def evaluate(data_dir: Path = DEFAULT_DATA, columns: list[str] = ALL_FEATURES) -> dict:
    """Evaluate the baseline on the prepared data."""
    scans, features = load_features(data_dir)
    if not (data_dir / "external_scans.csv").is_file():
        return cross_validate(scans, features[columns])
    external, external_features = load_features(data_dir, "external_")
    return cross_validate(scans, features[columns], external, external_features[columns])


def main() -> None:
    if not (DEFAULT_DATA / "scans.csv").is_file():
        raise SystemExit("The data is not ready. Run this first: python scripts/prepare_data.py")
    output = Path("data/runs/baseline") / datetime.now().strftime("%Y-%m-%d-%H%M")
    saved = {}
    for name, columns in {"demographics": DEMOGRAPHICS, "with fluid": ALL_FEATURES}.items():
        saved[name] = results = evaluate(columns=columns)
        print(f"\n{name}: {', '.join(columns)}")
        print(pd.DataFrame({key: results[key] for key in ("mean", "std")}).round(3).to_string())
        for group, metrics in {**results["datasets"], "external": results["external"]}.items():
            if metrics is not None:
                print(f"{group}: AUC {metrics['auc']:.3f}, {metrics['balanced_accuracy']:.3f}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(saved, indent=2))
    print(f"\nSaved to {output}")
