"""Combine a trained 3D MRI model's logits with tabular features via leak-free stacking.

Each fold's meta-model is fit strictly on that fold's validation predictions (people the MRI
model never trained on) and evaluated on the held-out test fold and external hospital.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.special import logit as scipy_logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hafiza.baseline.features import ALL_FEATURES, DEMOGRAPHICS, build_demographics, build_features
from hafiza.baseline.run import DEFAULT_DATA
from hafiza.baseline.run import evaluate as evaluate_baseline
from hafiza.data.folds import N_FOLDS
from hafiza.data.region import Region
from hafiza.evaluation.metrics import evaluate_scans, person_weights, summarize
from hafiza.evaluation.report import compare
from hafiza.evaluation.runs import BASELINE, RUNS, choose_runs, fits_the_data

STACK_FILE = "models.json"
MRI_LOGIT = "mri_logit"
DEFAULT_COLUMNS = [MRI_LOGIT, *DEMOGRAPHICS]
WITH_FLUID_COLUMNS = [MRI_LOGIT, *ALL_FEATURES]
# Mild L2 regularization so 5-parameter meta-models never overfit a single validation fold.
REGULARIZATION_C = 0.5


def stack_name(region: Region) -> str:
    """Return the run folder name for the stacked model of a region."""
    return f"stack_{region.name}"


def _extract_logits(table: pd.DataFrame) -> np.ndarray:
    """Read saved logits, or recover them from clipped probabilities for older runs."""
    if "logit" in table.columns:
        return table["logit"].to_numpy(dtype=np.float64)
    probs = np.clip(table["probability"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return scipy_logit(probs)


def _load_tabular(
    data_dir: Path, prefix: str, include_fluid: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load scan metadata and build tabular features."""
    scans = pd.read_csv(data_dir / f"{prefix}scans.csv")
    if include_fluid:
        crops = np.load(data_dir / f"{prefix}crops.npy", mmap_mode="r")
        return scans, build_features(scans, crops)
    return scans, build_demographics(scans)


def _join_logits(
    scans: pd.DataFrame, features: pd.DataFrame, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align scan rows and tabular features with a prediction table that has a `row` column."""
    rows = predictions["row"].to_numpy(dtype=int)
    aligned_scans = scans.iloc[rows].reset_index(drop=True)
    aligned_features = features.iloc[rows].reset_index(drop=True).copy()
    aligned_features[MRI_LOGIT] = _extract_logits(predictions)
    return aligned_scans, aligned_features


def fit_stacker(
    scans: pd.DataFrame,
    features: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    columns: list[str] = DEFAULT_COLUMNS,
    c_value: float = REGULARIZATION_C,
) -> list[dict]:
    """Fit one L2-regularized logistic stacker per fold using only that fold's validation rows."""
    models = []
    for fold in range(N_FOLDS):
        part = validation_predictions[validation_predictions["test_fold"] == fold]
        if part.empty:
            raise ValueError(f"Missing validation predictions for fold {fold}")
        val_scans, val_features = _join_logits(scans, features, part)
        x_val = val_features[columns]
        scaler = StandardScaler().fit(x_val)
        model = LogisticRegression(C=c_value).fit(
            scaler.transform(x_val),
            val_scans["label"] == "AD",
            sample_weight=person_weights(val_scans["person_id"]),
        )
        models.append(
            {
                "fold": fold,
                "columns": list(columns),
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "weights": model.coef_[0].tolist(),
                "bias": float(model.intercept_[0]),
            }
        )
    return models


def predict_stacker(model: dict, features: pd.DataFrame) -> np.ndarray:
    """Return AD probabilities from one fold's fitted stacker."""
    values = (features[model["columns"]].to_numpy(dtype=np.float64) - model["mean"]) / model[
        "scale"
    ]
    return expit(values @ np.array(model["weights"]) + model["bias"])


def evaluate_stacker(
    models: list[dict],
    scans: pd.DataFrame,
    features: pd.DataFrame,
    test_predictions: pd.DataFrame,
    external_scans: pd.DataFrame | None = None,
    external_features: pd.DataFrame | None = None,
    external_predictions: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame | None]:
    """Evaluate per-fold stackers on held-out test folds and ensemble them on external scans."""
    parts, metrics = [], []
    for model in models:
        fold = int(model["fold"])
        pred_part = test_predictions[test_predictions["fold"] == fold]
        if pred_part.empty:
            raise ValueError(f"Missing test predictions for fold {fold}")
        test_scans, test_features = _join_logits(scans, features, pred_part)
        probs = predict_stacker(model, test_features)
        part = test_scans[["person_id", "label", "cohort", "fold"]].assign(
            row=pred_part["row"].to_numpy(dtype=int),
            probability=probs,
        )
        parts.append(part)
        metrics.append({"fold": fold} | evaluate_scans(part))

    all_predictions = pd.concat(parts, ignore_index=True)
    external_out = None
    if (
        external_scans is not None
        and external_features is not None
        and external_predictions is not None
    ):
        ext_features = external_features.copy()
        ext_features[MRI_LOGIT] = _extract_logits(external_predictions)
        ext_probs = np.mean([predict_stacker(model, ext_features) for model in models], axis=0)
        external_out = external_scans.assign(probability=ext_probs)
    return summarize(all_predictions, external_out, metrics), all_predictions, external_out


def train(
    mri_run: Path,
    data_dir: Path,
    output: Path,
    include_fluid: bool = False,
) -> dict:
    """Fit and evaluate Option B stacking for a trained MRI run and save all outputs."""
    val_path = mri_run / "validation_predictions.csv"
    if not val_path.is_file():
        raise SystemExit(
            f"{val_path} is missing. Train the MRI model again with the current code so "
            "validation logits are saved for leak-free stacking."
        )
    scans, features = _load_tabular(data_dir, "", include_fluid)
    if not fits_the_data(mri_run, scans):
        raise SystemExit(f"{mri_run} was trained on different data; train the MRI model again.")
    val_predictions = pd.read_csv(val_path)
    test_predictions = pd.read_csv(mri_run / "predictions.csv")

    ext_scans, ext_features, ext_predictions = None, None, None
    if (data_dir / "external_scans.csv").is_file() and (
        mri_run / "external_predictions.csv"
    ).is_file():
        ext_scans, ext_features = _load_tabular(data_dir, "external_", include_fluid)
        ext_predictions = pd.read_csv(mri_run / "external_predictions.csv")

    columns = WITH_FLUID_COLUMNS if include_fluid else DEFAULT_COLUMNS
    models = fit_stacker(scans, features, val_predictions, columns=columns)
    results, predictions, external_out = evaluate_stacker(
        models, scans, features, test_predictions, ext_scans, ext_features, ext_predictions
    )
    results = {
        "mri_run": str(mri_run),
        "columns": columns,
        "include_fluid": include_fluid,
    } | results

    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    if external_out is not None:
        external_out.to_csv(output / "external_predictions.csv", index=False)
    (output / "results.json").write_text(json.dumps(results, indent=2))
    (output / STACK_FILE).write_text(json.dumps(models, indent=2))
    return results


def evaluate_saved(stack_run: Path, data_dir: Path) -> dict:
    """Re-evaluate a saved stacking run on the prepared data."""
    models = json.loads((stack_run / STACK_FILE).read_text())
    meta = json.loads((stack_run / "results.json").read_text())
    mri_run = Path(meta["mri_run"])
    include_fluid = bool(meta.get("include_fluid", False))
    scans, features = _load_tabular(data_dir, "", include_fluid)
    if not fits_the_data(mri_run, scans):
        raise SystemExit(f"{mri_run} was trained on different data; train again.")
    test_predictions = pd.read_csv(mri_run / "predictions.csv")
    ext_scans, ext_features, ext_predictions = None, None, None
    if (data_dir / "external_scans.csv").is_file() and (
        mri_run / "external_predictions.csv"
    ).is_file():
        ext_scans, ext_features = _load_tabular(data_dir, "external_", include_fluid)
        ext_predictions = pd.read_csv(mri_run / "external_predictions.csv")
    results, _, _ = evaluate_stacker(
        models, scans, features, test_predictions, ext_scans, ext_features, ext_predictions
    )
    return results


def _newest_stack_run(region: Region, folder: Path = RUNS) -> Path:
    name = stack_name(region)
    found = [
        run
        for run in sorted((folder / name).glob("2*"), reverse=True)
        if (run / STACK_FILE).is_file()
    ]
    if not found:
        raise SystemExit(
            f"No trained stacker for {region.name}. Run: "
            f"python scripts/train/train_stack_{region.name}.py"
        )
    return found[0]


def train_main(region: Region) -> None:
    """Fit Option B stacking locally on the newest trained MRI run for `region`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--mri-run", type=Path, help="default: newest complete MRI training")
    parser.add_argument("--output", type=Path, help="default: a new folder in data/runs")
    parser.add_argument(
        "--include-fluid",
        action="store_true",
        help="also include fluid_fraction in the saved stacker",
    )
    options = parser.parse_args()
    mri_run = options.mri_run or choose_runs(options.data_dir, (region.name,))[region.name]
    output = options.output or RUNS / stack_name(region) / datetime.now().strftime("%Y-%m-%d-%H%M")
    results = train(mri_run, options.data_dir, output, include_fluid=options.include_fluid)

    # Compare baseline, pure MRI, Option B (demographics), and Option B (+fluid) side by side.
    mri_results = json.loads((mri_run / "results.json").read_text())
    rows = {
        BASELINE: evaluate_baseline(options.data_dir),
        region.name: mri_results,
        stack_name(region): results,
    }
    if not options.include_fluid and (options.data_dir / "crops.npy").is_file():
        scans, features = _load_tabular(options.data_dir, "", include_fluid=True)
        val_pred = pd.read_csv(mri_run / "validation_predictions.csv")
        test_pred = pd.read_csv(mri_run / "predictions.csv")
        ext_scans, ext_features, ext_pred = None, None, None
        if (options.data_dir / "external_scans.csv").is_file() and (
            mri_run / "external_predictions.csv"
        ).is_file():
            ext_scans, ext_features = _load_tabular(options.data_dir, "external_", True)
            ext_pred = pd.read_csv(mri_run / "external_predictions.csv")
        fluid_models = fit_stacker(scans, features, val_pred, columns=WITH_FLUID_COLUMNS)
        rows[f"{stack_name(region)} (+fluid)"] = evaluate_stacker(
            fluid_models, scans, features, test_pred, ext_scans, ext_features, ext_pred
        )[0]
    print(compare(rows))
    print(f"\nSaved to {output}")


def test_main(region: Region) -> None:
    """Re-evaluate the newest saved Option B stacker locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run", type=Path, help="default: newest trained stacker")
    options = parser.parse_args()
    stack_run = options.run or _newest_stack_run(region)
    print(compare({stack_name(region): evaluate_saved(stack_run, options.data_dir)}))
