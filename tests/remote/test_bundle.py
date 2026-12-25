import io
import subprocess
import sys
import tarfile
import time

import numpy as np
import pandas as pd
import pytest

from hafiza.remote.bundle import build_bundle, checksum, join_script, split_parts


@pytest.fixture
def data_dir(tmp_path):
    np.save(tmp_path / "crops.npy", np.random.default_rng(0).random((4, 8, 8, 8), np.float32))
    pd.DataFrame({"person_id": list("abcd"), "label": "AD", "fold": 0, "age": 70}).to_csv(
        tmp_path / "scans.csv", index=False
    )
    return tmp_path


def run_join(parts, target):
    script = join_script(str(parts[0].parent), str(target), [checksum(part) for part in parts])
    return script, lambda: subprocess.run([sys.executable, "-c", script], capture_output=True)


def test_parts_are_joined_into_the_same_data(data_dir, tmp_path):
    parts = split_parts(build_bundle(data_dir), tmp_path / "parts", size=1000)
    assert len(parts) > 3
    _, join = run_join(parts, tmp_path / "target")
    assert join().returncode == 0
    crops = np.load(tmp_path / "target/data/crops.npy")
    assert np.allclose(crops, np.load(data_dir / "crops.npy"), atol=1e-3)
    assert list(pd.read_csv(tmp_path / "target/data/scans.csv")) == ["person_id", "label", "fold"]
    assert (tmp_path / "target/src/hafiza/training/run.py").exists()


def test_damaged_part_is_noticed(data_dir, tmp_path):
    parts = split_parts(build_bundle(data_dir), tmp_path / "parts", size=1000)
    _, join = run_join(parts, tmp_path / "target")
    parts[1].write_bytes(b"broken")
    result = join()
    assert result.returncode != 0
    assert b"damaged or missing parts: [1]" in result.stderr


def test_code_only_bundle_has_no_data(tmp_path):
    parts = split_parts(build_bundle(None), tmp_path / "parts")
    _, join = run_join(parts, tmp_path / "target")
    assert join().returncode == 0
    assert (tmp_path / "target/src/hafiza/training/run.py").exists()
    assert not (tmp_path / "target/data").exists()


def test_files_carry_the_current_time():
    with tarfile.open(fileobj=io.BytesIO(build_bundle(None)), mode="r:gz") as archive:
        assert all(abs(member.mtime - time.time()) < 60 for member in archive.getmembers())
