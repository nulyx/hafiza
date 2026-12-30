import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from hafiza.training.calibration import fit_calibration


def test_calibration_corrects_shifted_logits_and_preserves_auc():
    rng = np.random.default_rng(0)
    targets = np.array([1] * 40 + [0] * 40, dtype=np.float64)
    # Strongly positive-biased and overconfident logits, similar to AD-skewed predictions.
    logits = np.where(targets == 1, 3.0, 0.8) + rng.normal(0.0, 0.5, size=80)
    weights = np.ones(80, dtype=np.float64)

    temp, bias = fit_calibration(logits, targets, weights)
    calibrated = logits / temp + bias

    assert temp > 0
    assert bias < 0
    assert roc_auc_score(targets, expit(calibrated)) == pytest.approx(
        roc_auc_score(targets, expit(logits))
    )
    # Calibration moves the 0.5 decision cutoff between the two classes.
    assert (expit(calibrated[targets == 0]) < 0.5).mean() > (
        expit(logits[targets == 0]) < 0.5
    ).mean()


def test_calibration_falls_back_on_single_class_validation():
    temp, bias = fit_calibration(np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    assert (temp, bias) == (1.0, 0.0)
