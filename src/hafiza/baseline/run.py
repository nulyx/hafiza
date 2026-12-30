"""Train and test the baseline model on the same people as the CNN.

Usage: python scripts/train/train_baseline.py and python scripts/test/test_baseline.py
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hafiza.baseline.features import ALL_FEATURES, DEMOGRAPHICS, build_features
from hafiza.data.folds import N_FOLDS, split_scans
from hafiza.evaluation.metrics import evaluate_scans, person_weights, summarize
from hafiza.evaluation.report import compare
from hafiza.evaluation.runs import BASELINE, BASELINE_FILE, RUNS, choose_runs

DEFAULT_DATA = Path("data/processed")


def load_features(data_dir: Path, prefix: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a scan table and compute its features."""
    scans = pd.read_csv(data_dir / f"{prefix}scans.csv")
    crops = np.load(data_dir / f"{prefix}crops.npy", mmap_mode="r")
    return scans, build_features(scans, crops)


def fit(scans: pd.DataFrame, features: pd.DataFrame) -> list[dict]:
    """Train one model per fold and return them as plain numbers.

    The validation fold stays unused so that the CNN is trained on the same people.
    """
    models = []
    for fold in range(N_FOLDS):
        train = split_scans(scans, fold)[0]
        scaler = StandardScaler().fit(features.loc[train.index])
        model = LogisticRegression().fit(
            scaler.transform(features.loc[train.index]),
            train["label"] == "AD",
            sample_weight=person_weights(train["person_id"]),
        )
        models.append(
            {
                "columns": list(features.columns),
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "weights": model.coef_[0].tolist(),
                "bias": float(model.intercept_[0]),
            }
        )
    return models


def predict(model: dict, features: pd.DataFrame) -> np.ndarray:
    """Return the AD probability of every scan."""
    values = (features[model["columns"]].to_numpy() - model["mean"]) / model["scale"]
    return expit(values @ np.array(model["weights"]) + model["bias"])


def predict_test_folds(
    models: list[dict], scans: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    """Predict every scan with the model that has never seen the person."""
    parts = []
    for fold, model in enumerate(models):
        test = split_scans(scans, fold)[2]
        parts.append(test.assign(probability=predict(model, features.loc[test.index])))
    return pd.concat(parts)


def evaluate_tables(
    models: list[dict],
    scans: pd.DataFrame,
    features: pd.DataFrame,
    external: pd.DataFrame | None = None,
    external_features: pd.DataFrame | None = None,
) -> dict:
    """Test the models on their test folds and, all together, on the external scans."""
    predictions = predict_test_folds(models, scans, features)
    metrics = [{"fold": fold} | evaluate_scans(part) for fold, part in predictions.groupby("fold")]
    if external is not None:
        probabilities = [predict(model, external_features) for model in models]
        external = external.assign(probability=np.mean(probabilities, axis=0))
    return summarize(predictions, external, metrics)


def cross_validate(
    scans: pd.DataFrame,
    features: pd.DataFrame,
    external: pd.DataFrame | None = None,
    external_features: pd.DataFrame | None = None,
) -> dict:
    """Train on the training folds and test on the test folds."""
    return evaluate_tables(fit(scans, features), scans, features, external, external_features)


def evaluate_models(models: list[dict], data_dir: Path = DEFAULT_DATA) -> dict:
    """Test trained models on the prepared data."""
    external = ()
    if (data_dir / "external_scans.csv").is_file():
        external = load_features(data_dir, "external_")
    return evaluate_tables(models, *load_features(data_dir), *external)


def evaluate(data_dir: Path = DEFAULT_DATA, columns: list[str] = ALL_FEATURES) -> dict:
    """Train and test the baseline on the prepared data."""
    scans, features = load_features(data_dir)
    return evaluate_models(fit(scans, features[columns]), data_dir)


def train(data_dir: Path, output: Path) -> dict:
    """Train the baseline, save it and return its results."""
    scans, features = load_features(data_dir)
    models = fit(scans, features[ALL_FEATURES])
    results = evaluate_models(models, data_dir)
    predictions = predict_test_folds(models, scans, features)
    output.mkdir(parents=True, exist_ok=True)
    predictions[["person_id", "label", "cohort", "fold", "probability"]].rename_axis("row").to_csv(
        output / "predictions.csv"
    )
    (output / "results.json").write_text(json.dumps(results, indent=2))
    (output / BASELINE_FILE).write_text(json.dumps(models, indent=2))
    return results


def train_main() -> None:
    """Train the baseline on this computer. It takes a few seconds."""
    if not (DEFAULT_DATA / "scans.csv").is_file():
        raise SystemExit(
            "The data is not ready. Run this first: python scripts/data/prepare_data.py"
        )
    output = RUNS / BASELINE / datetime.now().strftime("%Y-%m-%d-%H%M")
    results = train(DEFAULT_DATA, output)
    # Shows how much the fluid adds to what age, sex and head size already tell.
    print(compare({"without fluid": evaluate(columns=DEMOGRAPHICS), BASELINE: results}))
    print(f"\nSaved to {output}")


def test_main() -> None:
    """Test the newest trained baseline on this computer."""
    run = choose_runs(DEFAULT_DATA, (BASELINE,))[BASELINE]
    models = json.loads((run / BASELINE_FILE).read_text())
    print(compare({BASELINE: evaluate_models(models)}))
