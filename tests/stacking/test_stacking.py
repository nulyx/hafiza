import json

import numpy as np
import pandas as pd
import pytest

from hafiza.stacking.run import (
    DEFAULT_COLUMNS,
    WITH_FLUID_COLUMNS,
    evaluate_saved,
    train,
)


def _make_dataset(folder, count=100, ext_count=20):
    rng = np.random.default_rng(0)
    # Age correlates with MRI shrinkage even in healthy people; true AD has higher MRI logit
    # relative to age. Option B should learn a negative/corrective weight on age!
    is_ad = np.array([i % 2 == 0 for i in range(count)])
    age = rng.uniform(60, 88, size=count)
    sex = rng.choice(["male", "female"], size=count)
    tiv = rng.normal(1500, 120, size=count)
    # MRI logit increases with both AD and normal aging.
    mri_logit = 1.6 * is_ad.astype(float) + 0.12 * (age - 74.0) + rng.normal(0, 0.3, size=count)
    scans = pd.DataFrame(
        {
            "person_id": [f"p{i}" for i in range(count)],
            "label": np.where(is_ad, "AD", "CN"),
            "cohort": ["OASIS" if i % 4 < 2 else "BrainLat-A" for i in range(count)],
            "age": age,
            "sex": sex,
            "total_intracranial_volume": tiv,
            "fold": [i // 2 % 5 for i in range(count)],
        }
    )
    scans.to_csv(folder / "scans.csv", index=False)
    crops = rng.uniform(0.2, 0.9, size=(count, 8, 8, 8)).astype(np.float16)
    np.save(folder / "crops.npy", crops)

    ext_ad = np.array([i % 2 == 0 for i in range(ext_count)])
    ext_age = rng.uniform(62, 86, size=ext_count)
    ext_logit = 1.6 * ext_ad.astype(float) + 0.12 * (ext_age - 74.0) + rng.normal(0, 0.3, ext_count)
    ext_scans = pd.DataFrame(
        {
            "person_id": [f"e{i}" for i in range(ext_count)],
            "label": np.where(ext_ad, "AD", "CN"),
            "cohort": ["Zenodo"] * ext_count,
            "age": ext_age,
            "sex": rng.choice(["male", "female"], size=ext_count),
            "total_intracranial_volume": rng.normal(1500, 120, size=ext_count),
        }
    )
    ext_scans.to_csv(folder / "external_scans.csv", index=False)
    np.save(
        folder / "external_crops.npy",
        rng.uniform(0.2, 0.9, (ext_count, 8, 8, 8)).astype(np.float16),
    )

    mri_run = folder / "mri_run"
    mri_run.mkdir()
    test_parts, val_parts = [], []
    for fold in range(5):
        test_mask = scans["fold"] == fold
        val_mask = scans["fold"] == (fold + 1) % 5
        test_parts.append(
            scans[test_mask][["person_id", "label", "cohort", "fold"]].assign(
                row=scans.index[test_mask],
                probability=1 / (1 + np.exp(-mri_logit[test_mask])),
                logit=mri_logit[test_mask],
            )
        )
        val_parts.append(
            scans[val_mask][["person_id", "label", "cohort", "fold"]].assign(
                test_fold=fold,
                row=scans.index[val_mask],
                probability=1 / (1 + np.exp(-mri_logit[val_mask])),
                logit=mri_logit[val_mask],
            )
        )
    pd.concat(test_parts).to_csv(mri_run / "predictions.csv", index=False)
    pd.concat(val_parts).to_csv(mri_run / "validation_predictions.csv", index=False)
    ext_scans.assign(
        probability=1 / (1 + np.exp(-ext_logit)),
        logit=ext_logit,
    ).to_csv(mri_run / "external_predictions.csv", index=False)
    return mri_run


def test_option_b_stacking_adjusts_for_age_and_reproduces_when_reloaded(tmp_path):
    mri_run = _make_dataset(tmp_path)
    out = tmp_path / "stack_out"
    results = train(mri_run, tmp_path, out, include_fluid=False)
    assert results["columns"] == DEFAULT_COLUMNS
    assert results["mean"]["auc"] > 0.9
    assert results["external"]["auc"] > 0.9
    saved_models = json.loads((out / "models.json").read_text())
    assert len(saved_models) == 5
    # Each fold stacker should learn a negative corrective weight on age given MRI logit.
    age_index = DEFAULT_COLUMNS.index("age")
    assert all(model["weights"][age_index] < 0 for model in saved_models)
    reloaded = evaluate_saved(out, tmp_path)
    assert reloaded["mean"] == pytest.approx(results["mean"])
    assert reloaded["external"] == pytest.approx(results["external"])


def test_option_b_stacking_supports_optional_fluid_fraction(tmp_path):
    mri_run = _make_dataset(tmp_path)
    out = tmp_path / "stack_fluid"
    results = train(mri_run, tmp_path, out, include_fluid=True)
    assert results["columns"] == WITH_FLUID_COLUMNS
    assert 0 <= results["mean"]["auc"] <= 1
