import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hafiza.remote import colab, train

# Most of these tests train a tiny network on the pretended Colab machine.
pytestmark = pytest.mark.model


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
    monkeypatch.setattr(colab, "REMOTE", str(root / "hafiza"))
    monkeypatch.setattr(colab.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(train, "POLL_SECONDS", 0)
    return root


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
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
        np.save(folder / f"{prefix}crops.npy", rng.random((count, 16, 8, 8), np.float32))
    return folder


def test_whole_training_with_a_lost_connection(machine, data_dir, tmp_path, capsys):
    (machine / "fail_upload").touch()
    (machine / "fail_download").touch()
    output = tmp_path / "result"
    train.train(data_dir, output, ["--epochs", "1"], "T4")
    assert len(list(output.glob("fold*_seed0.pt"))) == 5
    assert json.loads((output / "results.json").read_text())["external"] is not None
    assert not (machine / "open").exists()
    assert "External hospital" in capsys.readouterr().out


def test_failed_training_shows_the_log_and_closes_the_session(machine, data_dir, tmp_path):
    with pytest.raises(RuntimeError, match="unrecognized arguments"):
        train.train(data_dir, tmp_path / "result", ["--wrong"], "T4")
    assert not (machine / "open").exists()


def test_running_training_is_followed_and_not_started_again(machine, data_dir, tmp_path):
    colab.open_session("T4")
    colab.send(data_dir)
    colab.start(["--epochs", "1", "--folds", "0"])
    train.train(data_dir, tmp_path / "result", [], "T4")
    assert len(list((tmp_path / "result").glob("*.pt"))) == 1
    calls = (machine / "calls.txt").read_text().split()
    assert calls.count("new") == 1


def test_session_stays_open_when_the_models_cannot_be_saved(
    machine, data_dir, tmp_path, monkeypatch
):
    def fail(output):
        raise colab.ColabError("disk problem")

    monkeypatch.setattr(colab, "fetch", fail)
    with pytest.raises(colab.ColabError):
        train.train(data_dir, tmp_path / "result", ["--epochs", "1", "--folds", "0"], "T4")
    assert (machine / "open").exists()


def test_session_is_closed_when_the_upload_fails(machine, data_dir, tmp_path, monkeypatch):
    def fail(folder):
        raise KeyboardInterrupt

    monkeypatch.setattr(colab, "send", fail)
    with pytest.raises(KeyboardInterrupt):
        train.train(data_dir, tmp_path / "result", [], "T4")
    assert not (machine / "open").exists()
