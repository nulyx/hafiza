import json

import numpy as np
import pandas as pd
import pytest

from hafiza.baseline.run import evaluate
from hafiza.data.region import REGIONS
from hafiza.evaluation.report import compare
from hafiza.remote.train import make_job


def save_data(folder):
    folder.mkdir()
    rng = np.random.default_rng(0)
    for prefix, count in {"": 40, "external_": 8}.items():
        pd.DataFrame(
            {
                "person_id": [f"p{number}" for number in range(count)],
                "label": ["AD", "CN"] * (count // 2),
                "cohort": "OASIS",
                "fold": [number // 2 % 5 for number in range(count)],
                "age": rng.integers(60, 90, count),
                "sex": "male",
                "total_intracranial_volume": 1500.0,
            }
        ).to_csv(folder / f"{prefix}scans.csv", index=False)
        crops = rng.random((count, 16, 8, 8), np.float32).astype(np.float16)
        np.save(folder / f"{prefix}crops.npy", crops)
        np.save(folder / f"{prefix}brains.npy", crops)


@pytest.mark.model
@pytest.mark.parametrize("region", REGIONS.values(), ids=list(REGIONS))
def test_whole_training_on_the_pretended_machine(machine, tmp_path, region):
    save_data(tmp_path / "data")
    output = tmp_path / "result"
    make_job(tmp_path / "data", epochs=1, seeds=1, region=region).run(output, "T4")
    assert len(list(output.glob("fold*_seed0.pt"))) == 5
    results = json.loads((output / "results.json").read_text())
    assert results["region"] == region.name
    assert "External hospital" in compare(results, evaluate(tmp_path / "data"))
    assert not (machine / "open").exists()
