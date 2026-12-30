"""Calibrate model logits strictly on the validation fold using temperature and bias scaling."""

import math

import numpy as np
import torch
from scipy.optimize import minimize

MIN_TEMPERATURE = 0.25
MAX_TEMPERATURE = 4.0
MAX_BIAS = 2.0


def fit_calibration(
    logits: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    penalty: float = 0.05,
) -> tuple[float, float]:
    """Fit regularized temperature (> 0) and bias on validation logits.

    Temperature scaling preserves ROC-AUC monotonically while improving probability calibration,
    and bias aligns the 0.5 threshold with person-weighted validation balance.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    total_weight = float(weights.sum())
    if len(logits) < 2 or total_weight <= 0 or len(np.unique(targets)) < 2:
        return 1.0, 0.0
    norm_weights = weights / total_weight

    def objective(params: np.ndarray) -> float:
        log_temp, bias = float(params[0]), float(params[1])
        scaled = logits * math.exp(-log_temp) + bias
        bce = np.logaddexp(0.0, scaled) - targets * scaled
        reg = penalty * (log_temp * log_temp + bias * bias)
        return float(np.dot(norm_weights, bce) + reg)

    result = minimize(
        objective,
        x0=np.array([0.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[
            (math.log(MIN_TEMPERATURE), math.log(MAX_TEMPERATURE)),
            (-MAX_BIAS, MAX_BIAS),
        ],
    )
    if not result.success or not np.isfinite(result.x).all():
        return 1.0, 0.0
    return float(math.exp(result.x[0])), float(result.x[1])


def apply_calibration(logits: torch.Tensor, temperature: float, bias: float) -> torch.Tensor:
    """Apply saved temperature and bias calibration to raw logits."""
    return logits / temperature + bias
