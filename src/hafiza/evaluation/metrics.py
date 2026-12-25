"""Classification metrics in which every person counts equally."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score


def person_weights(person_ids: pd.Series) -> np.ndarray:
    """Weight scans so that people with many scans do not count more than others."""
    return (1 / person_ids.map(person_ids.value_counts())).to_numpy()


def compute_metrics(
    is_ad: np.ndarray, ad_probability: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    """Compare AD probabilities with the true labels, using 0.5 as the decision threshold."""
    predicted = ad_probability >= 0.5
    sensitivity_ad = recall_score(is_ad, predicted, pos_label=True, sample_weight=weights)
    sensitivity_cn = recall_score(is_ad, predicted, pos_label=False, sample_weight=weights)
    return {
        "accuracy": float(accuracy_score(is_ad, predicted, sample_weight=weights)),
        "balanced_accuracy": float((sensitivity_ad + sensitivity_cn) / 2),
        "auc": float(roc_auc_score(is_ad, ad_probability, sample_weight=weights)),
        "sensitivity_ad": float(sensitivity_ad),
        "sensitivity_cn": float(sensitivity_cn),
    }
