"""Evaluate the baseline model with person-level cross-validation."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hafiza.baseline.features import ALL_FEATURES, DEMOGRAPHICS, build_features
from hafiza.data.folds import N_FOLDS, split_scans
from hafiza.data.prepare import DEFAULT_OUTPUT
from hafiza.evaluation.metrics import compute_metrics, person_weights


def cross_validate(scans: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Train on the training folds and return the test metrics of every fold.

    The validation fold stays unused so that the CNN is trained on the same people.
    """
    results = []
    for fold in range(N_FOLDS):
        train, _, test = split_scans(scans, fold)
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(
            features.loc[train.index],
            train["label"] == "AD",
            logisticregression__sample_weight=person_weights(train["person_id"]),
        )
        probability = model.predict_proba(features.loc[test.index])[:, 1]
        is_ad = (test["label"] == "AD").to_numpy()
        results.append(compute_metrics(is_ad, probability, person_weights(test["person_id"])))
    return pd.DataFrame(results).rename_axis("fold")


def main(data_dir: Path = DEFAULT_OUTPUT) -> None:
    scans = pd.read_csv(data_dir / "scans.csv")
    features = build_features(scans, np.load(data_dir / "crops.npy", mmap_mode="r"))
    for name, columns in {"demographics": DEMOGRAPHICS, "with fluid": ALL_FEATURES}.items():
        results = cross_validate(scans, features[columns])
        print(f"\n{name}: {', '.join(columns)}")
        print(results.agg(["mean", "std"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
