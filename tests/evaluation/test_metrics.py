import numpy as np
import pandas as pd
import pytest

from hafiza.evaluation.metrics import compute_metrics, person_weights


def test_every_person_has_the_same_total_weight():
    ids = pd.Series(["a", "a", "a", "b"])
    weights = person_weights(ids)
    assert weights[:3].sum() == pytest.approx(weights[3])


def test_metrics_use_weights_and_separate_the_classes():
    is_ad = np.array([True, True, True, False, False])
    probability = np.array([0.9, 0.8, 0.2, 0.1, 0.6])
    metrics = compute_metrics(is_ad, probability, np.array([0.5, 0.5, 1, 1, 1]))
    assert metrics["sensitivity_ad"] == pytest.approx(0.5)
    assert metrics["sensitivity_cn"] == pytest.approx(0.5)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.5)
    strict = compute_metrics(is_ad, probability, np.array([0.5, 0.5, 1, 1, 1]), threshold=0.7)
    assert strict["sensitivity_cn"] == pytest.approx(1.0)
