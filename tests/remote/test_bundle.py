import json
import subprocess
import sys
import tarfile
import time

import numpy as np
import pandas as pd
import pytest

from hafiza.remote.bundle import (
    checksum,
    join_parts,
    join_script,
    pack_parts,
    pack_source,
    split_parts,
)


@pytest.fixture
def data_dir(tmp_path):
    crops = np.random.default_rng(0).random((4, 8, 8, 8), np.float32).astype(np.float16)
    np.save(tmp_path / "crops.npy", crops)
    pd.DataFrame({"person_id": list("abcd"), "label": "AD", "fold": 0, "age": 70}).to_csv(
        tmp_path / "scans.csv", index=False
    )
    return tmp_path


def make_parts(data_dir, tmp_path):
    pack_source(tmp_path / "archive", data_dir)
    return split_parts(tmp_path / "archive", tmp_path / "parts", size=1000)


def run_join(parts, target):
    script = join_script(str(parts[0].parent), str(target), [checksum(part) for part in parts])
    return lambda: subprocess.run([sys.executable, "-c", script], capture_output=True)


def test_parts_are_joined_into_the_same_data(data_dir, tmp_path):
    parts = make_parts(data_dir, tmp_path)
    assert len(parts) > 3
    join = run_join(parts, tmp_path / "target")
    # A lost answer makes the caller ask again, which must not fail.
    assert join().returncode == join().returncode == 0
    crops = np.load(tmp_path / "target/data/crops.npy")
    assert np.array_equal(crops, np.load(data_dir / "crops.npy"))
    assert list(pd.read_csv(tmp_path / "target/data/scans.csv")) == ["person_id", "label", "fold"]
    assert (tmp_path / "target/src/hafiza/training/run.py").exists()


def test_damaged_part_is_noticed(data_dir, tmp_path):
    parts = make_parts(data_dir, tmp_path)
    checksums = [checksum(part) for part in parts]
    join = run_join(parts, tmp_path / "target")
    parts[1].write_bytes(b"broken")
    result = join()
    assert result.returncode != 0
    assert b"damaged or missing parts: [1]" in result.stderr
    with pytest.raises(ValueError, match=r"damaged or missing parts: \[1\]"):
        join_parts(tmp_path / "parts", checksums, tmp_path / "target")


def test_source_without_data_carries_the_current_time(tmp_path):
    pack_source(tmp_path / "archive")
    with tarfile.open(tmp_path / "archive") as archive:
        members = archive.getmembers()
    assert all(member.name.startswith("src/hafiza/") for member in members)
    assert all(abs(member.mtime - time.time()) < 60 for member in members)


def test_results_folder_is_packed_and_listed(tmp_path, capsys):
    (tmp_path / "run").mkdir()
    (tmp_path / "run/model.pt").write_bytes(b"weights")
    pack_parts(tmp_path / "run", tmp_path / "parts")
    listing = json.loads(capsys.readouterr().out)
    assert [name for name, _, _ in listing] == ["part0000"]
    join_parts(tmp_path / "parts", [value for _, _, value in listing], tmp_path / "target")
    assert (tmp_path / "target/model.pt").read_bytes() == b"weights"
