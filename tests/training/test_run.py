import json

import numpy as np
import pandas as pd

from hafiza.training.fold import Config
from hafiza.training.run import run


def test_run_saves_results_for_every_test_scan(tmp_path):
    scans = pd.DataFrame(
        {
            "person_id": [f"p{number}" for number in range(40)],
            "label": ["AD", "CN"] * 20,
            "fold": [number // 2 % 5 for number in range(40)],
        }
    )
    scans.to_csv(tmp_path / "scans.csv", index=False)
    crops = np.random.default_rng(0).random((40, 8, 8, 8), np.float32).astype(np.float16)
    np.save(tmp_path / "crops.npy", crops)
    run(tmp_path, tmp_path / "out", Config(epochs=2), folds=[0, 1], seeds=2)
    results = json.loads((tmp_path / "out/results.json").read_text())
    assert [row["fold"] for row in results["folds"]] == [0, 1]
    predictions = pd.read_csv(tmp_path / "out/predictions.csv")
    assert sorted(predictions["row"]) == scans.index[scans["fold"] < 2].tolist()
    assert len(list((tmp_path / "out").glob("*.pt"))) == 4
