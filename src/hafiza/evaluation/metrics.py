"""Classification metrics in which every person counts equally."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score


def person_weights(person_ids: pd.Series) -> np.ndarray:
    """Weight scans so that people with many scans do not count more than others."""
    return (1 / person_ids.map(person_ids.value_counts())).to_numpy()


def compute_metrics(
    is_ad: np.ndarray,
    ad_probability: np.ndarray,
    weights: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compare AD probabilities with the true labels, using `threshold` as the decision cutoff."""
    predicted = ad_probability >= threshold
    sensitivity_ad = recall_score(
        is_ad, predicted, pos_label=True, sample_weight=weights, zero_division=0
    )
    sensitivity_cn = recall_score(
        is_ad, predicted, pos_label=False, sample_weight=weights, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(is_ad, predicted, sample_weight=weights)),
        "balanced_accuracy": float((sensitivity_ad + sensitivity_cn) / 2),
        "auc": float(roc_auc_score(is_ad, ad_probability, sample_weight=weights)),
        "sensitivity_ad": float(sensitivity_ad),
        "sensitivity_cn": float(sensitivity_cn),
    }


def evaluate_scans(predictions: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    """Compute the metrics of a table with the columns person_id, label and probability."""
    return compute_metrics(
        (predictions["label"] == "AD").to_numpy(),
        predictions["probability"].to_numpy(),
        person_weights(predictions["person_id"]),
        threshold=threshold,
    )


def summarize(
    predictions: pd.DataFrame, external: pd.DataFrame | None, metrics: list[dict[str, float]]
) -> dict:
    """Collect the results per fold, per dataset and for the external hospital."""
    table = pd.DataFrame(metrics).set_index("fold")
    datasets = predictions["cohort"].str.split("-").str[0]
    return {
        "folds": metrics,
        "mean": table.mean().to_dict(),
        "std": table.std().to_dict() if len(table) > 1 else None,
        "datasets": {name: evaluate_scans(part) for name, part in predictions.groupby(datasets)},
        "external": None if external is None else evaluate_scans(external),
    }
