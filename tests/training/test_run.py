import json

import numpy as np
import pandas as pd
import pytest

from hafiza.training.fold import Config
from hafiza.training.progress import Progress
from hafiza.training.run import run


def save_data(folder, prefix, count):
    scans = pd.DataFrame(
        {
            "person_id": [f"{prefix}p{number}" for number in range(count)],
            "label": ["AD", "CN"] * (count // 2),
            "cohort": ["OASIS", "OASIS", "BrainLat-A", "BrainLat-B"] * (count // 4),
            "fold": [number // 4 % 5 for number in range(count)],
        }
    )
    scans.to_csv(folder / f"{prefix}scans.csv", index=False)
    crops = np.random.default_rng(0).random((count, 16, 8, 8), np.float32).astype(np.float16)
    np.save(folder / f"{prefix}crops.npy", crops)
    return scans


@pytest.mark.model
def test_run_saves_results_for_every_test_scan(tmp_path):
    scans = save_data(tmp_path, "", 40)
    save_data(tmp_path, "external_", 8)
    run(tmp_path, tmp_path / "out", Config(epochs=2), folds=[0, 1], seeds=2)
    results = json.loads((tmp_path / "out/results.json").read_text())
    assert [row["fold"] for row in results["folds"]] == [0, 1]
    assert set(results["datasets"]) == {"OASIS", "BrainLat"}
    assert 0 <= results["external"]["auc"] <= 1
    predictions = pd.read_csv(tmp_path / "out/predictions.csv")
    assert sorted(predictions["row"]) == scans.index[scans["fold"] < 2].tolist()
    assert len(pd.read_csv(tmp_path / "out/external_predictions.csv")) == 8
    assert len(list((tmp_path / "out").glob("*.pt"))) == 4
    progress = json.loads((tmp_path / "out/progress.json").read_text())
    assert progress["done"] == progress["total"] == 8


def test_mismatched_crops_are_rejected(tmp_path):
    save_data(tmp_path, "", 40)
    np.save(tmp_path / "crops.npy", np.zeros((39, 16, 8, 8), np.float16))
    with pytest.raises(ValueError, match="40 scans do not match 39 crops"):
        run(tmp_path, tmp_path / "out", Config(epochs=1), folds=[0], seeds=1)


def test_early_stop_jumps_to_the_next_model(tmp_path):
    progress = Progress(tmp_path / "progress.json", models=2, epochs=10)
    progress.start_model()
    progress.finish_epoch({"epoch": 0, "validation_loss": 0.5})
    progress.finish_epoch({"epoch": 1, "validation_loss": 0.7})
    content = json.loads((tmp_path / "progress.json").read_text())
    assert (content["done"], content["epoch"], content["best"]) == (2, 2, 0.5)
    progress.finish_model()
    assert json.loads((tmp_path / "progress.json").read_text())["done"] == 10
