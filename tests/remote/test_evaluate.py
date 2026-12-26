import json

import pytest

from hafiza.baseline.run import train
from hafiza.data.region import REGIONS
from hafiza.evaluation.report import compare
from hafiza.remote.evaluate import make_job
from hafiza.training.fold import Config
from hafiza.training.run import run


@pytest.mark.model
def test_results_are_the_same_as_after_training(machine, tmp_path, save_data):
    data = tmp_path / "data"
    save_data(data)
    runs = {"baseline": tmp_path / "runs/baseline"}
    trained = {"baseline": train(data, runs["baseline"])}
    for name, region in REGIONS.items():
        runs[name] = tmp_path / "runs" / name
        trained[name] = run(data, runs[name], Config(epochs=1), list(range(5)), 2, region)
    make_job("all", data, runs).run(tmp_path / "result", "T4")
    results = json.loads((tmp_path / "result/results.json").read_text())
    assert list(results) == ["baseline", *REGIONS]
    for name in results:
        for group in ("mean", "external"):
            assert results[name][group] == pytest.approx(trained[name][group])
    assert compare(results).count("External hospital") == 1
    assert not (machine / "open").exists()


def test_age_and_sex_are_only_sent_for_the_baseline(tmp_path):
    job = make_job("brain", tmp_path, {"brain": tmp_path})
    assert job.images == ("brains.npy",)
    assert not {"age", "sex"} & set(job.columns)
    assert "age" in make_job("all", tmp_path, {"baseline": tmp_path}).columns
