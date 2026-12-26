import pandas as pd

from hafiza.evaluation.runs import find_runs, fits_the_data


def test_newest_complete_training_is_found(tmp_path):
    for name, folds in {"2026-01-01-1000": 5, "2026-01-02-1000": 5, "2026-01-03-1000": 3}.items():
        folder = tmp_path / "brain" / name
        folder.mkdir(parents=True)
        for fold in range(folds):
            (folder / f"fold{fold}_seed0.pt").touch()
    # This one was made before the baseline saved its models.
    (tmp_path / "baseline/2026-01-01-1000").mkdir(parents=True)
    assert find_runs(tmp_path) == {"brain": tmp_path / "brain/2026-01-02-1000"}


def test_models_from_other_folds_are_noticed(tmp_path):
    scans = pd.DataFrame({"person_id": list("abc"), "label": ["AD", "CN", "AD"], "fold": [1, 0, 2]})
    # The predictions are saved fold by fold, not in the order of the scans.
    saved = scans.assign(row=scans.index).sort_values("fold")
    saved.to_csv(tmp_path / "predictions.csv", index=False)
    assert fits_the_data(tmp_path, scans)
    assert not fits_the_data(tmp_path, scans.assign(fold=[0, 1, 2]))
    assert not fits_the_data(tmp_path, scans.iloc[:2])
