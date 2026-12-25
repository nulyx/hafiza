import os
import sys
from pathlib import Path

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
