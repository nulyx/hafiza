import json

import pytest

from hafiza.baseline.run import evaluate
from hafiza.data.region import REGIONS
from hafiza.evaluation.report import compare
from hafiza.remote.train import make_job


@pytest.mark.model
@pytest.mark.parametrize("region", REGIONS.values(), ids=list(REGIONS))
def test_whole_training_on_the_pretended_machine(machine, tmp_path, save_data, region):
    save_data(tmp_path / "data")
    output = tmp_path / "result"
    make_job(tmp_path / "data", epochs=1, seeds=1, region=region).run(output, "T4")
    assert len(list(output.glob("fold*_seed0.pt"))) == 5
    results = json.loads((output / "results.json").read_text())
    assert results["region"] == region.name
    assert "External hospital" in compare(
        {region.name: results, "baseline": evaluate(tmp_path / "data")}
    )
    assert not (machine / "open").exists()
