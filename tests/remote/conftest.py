import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hafiza.remote import colab, job


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Replace Colab with a local folder."""
    root = tmp_path / "colab"
    root.mkdir()
    monkeypatch.setenv("FAKE_COLAB", str(root))
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    fake = Path(__file__).with_name("fake_colab.py")
    monkeypatch.setattr(colab, "PROGRAM", [sys.executable, str(fake)])
    monkeypatch.setattr(colab.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(job, "REMOTE", str(root / "hafiza"))
    return root


@pytest.fixture
def save_data():
    """Return a function that writes a small data folder."""
    return _save_data


def _save_data(folder):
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
