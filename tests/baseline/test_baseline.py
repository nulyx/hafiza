import numpy as np
import pandas as pd
import pytest

from hafiza.baseline.features import build_features, fluid_fraction
from hafiza.baseline.run import cross_validate
from hafiza.data.folds import N_FOLDS, assign_folds


def make_scans(people=60):
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "person_id": [f"p{number}" for number in range(people)],
            "label": ["AD", "CN"] * (people // 2),
            "cohort": ["A-1"] * (people // 2) + ["B"] * (people // 2),
            "sex": ["female", "female", "male", "male"] * (people // 4),
            "age": rng.integers(60, 90, people),
            "total_intracranial_volume": rng.normal(1500, 100, people),
        }
    )
    return table.assign(fold=assign_folds(table))


def test_fluid_fraction_ignores_background():
    crop = np.array([0.0, 0.0, 0.3, 0.7, 0.9, 1.0])
    assert fluid_fraction(crop) == pytest.approx(0.25)


def test_build_features_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="do not match"):
        build_features(make_scans(), np.ones((3, 2, 2, 2)))


def test_cross_validation_finds_a_real_signal_but_not_noise():
    scans = make_scans()
    rng = np.random.default_rng(1)
    signal = (scans["label"] == "AD") + rng.normal(scale=0.1, size=len(scans))
    results = cross_validate(scans, pd.DataFrame({"signal": signal}))
    assert len(results["folds"]) == N_FOLDS
    assert min(fold["auc"] for fold in results["folds"]) > 0.95
    assert set(results["datasets"]) == {"A", "B"}
    assert results["external"] is None
    noise = cross_validate(scans, pd.DataFrame({"noise": rng.normal(size=len(scans))}))
    assert noise["mean"]["auc"] < 0.75


def test_external_people_are_only_predicted():
    scans, external = make_scans(), make_scans().drop(columns="fold")
    signal = pd.DataFrame({"signal": (scans["label"] == "AD").astype(float)})
    # The signal is reversed at the external hospital, which training must not notice.
    reversed_signal = pd.DataFrame({"signal": (external["label"] == "CN").astype(float)})
    results = cross_validate(scans, signal, external, reversed_signal)
    assert results["mean"]["auc"] == 1
    assert results["external"]["auc"] == 0
