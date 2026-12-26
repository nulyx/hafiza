import json

import pandas as pd
import pytest

from hafiza.data.region import REGIONS
from hafiza.evaluation.report import compare
from hafiza.remote.evaluate import find_runs, fits_the_data, make_job
from hafiza.training.fold import Config
from hafiza.training.run import run


def test_newest_complete_training_is_found(tmp_path):
    for name, folds in {"2026-01-01-1000": 5, "2026-01-02-1000": 5, "2026-01-03-1000": 3}.items():
        folder = tmp_path / "brain" / name
        folder.mkdir(parents=True)
        for fold in range(folds):
            (folder / f"fold{fold}_seed0.pt").touch()
    assert find_runs(tmp_path) == {"brain": tmp_path / "brain/2026-01-02-1000"}


def test_models_from_other_folds_are_noticed(tmp_path):
    scans = pd.DataFrame({"person_id": list("abc"), "label": ["AD", "CN", "AD"], "fold": [1, 0, 2]})
    # The predictions are saved fold by fold, not in the order of the scans.
    saved = scans.assign(row=scans.index).sort_values("fold")
    saved.to_csv(tmp_path / "predictions.csv", index=False)
    assert fits_the_data(tmp_path, scans)
    assert not fits_the_data(tmp_path, scans.assign(fold=[0, 1, 2]))
    assert not fits_the_data(tmp_path, scans.iloc[:2])


@pytest.mark.model
def test_results_are_the_same_as_after_training(machine, tmp_path, save_data):
    data = tmp_path / "data"
    save_data(data)
    runs, trained = {}, {}
    for name, region in REGIONS.items():
        runs[name] = tmp_path / "runs" / name
        trained[name] = run(data, runs[name], Config(epochs=1), list(range(5)), 2, region)
    make_job(data, runs).run(tmp_path / "result", "T4")
    results = json.loads((tmp_path / "result/results.json").read_text())
    assert list(results) == ["baseline", *REGIONS]
    for name in REGIONS:
        for group in ("mean", "external"):
            assert results[name][group] == pytest.approx(trained[name][group])
    assert compare(results).count("External hospital") == 1
    assert not (machine / "open").exists()
