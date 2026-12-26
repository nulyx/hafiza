import numpy as np
import pytest

from hafiza.data.region import REGIONS
from hafiza.remote.explain import make_job
from hafiza.training.fold import Config
from hafiza.training.run import run


@pytest.mark.model
def test_average_maps_arrive(machine, tmp_path, save_data):
    data = tmp_path / "data"
    save_data(data)
    runs = {name: tmp_path / "runs" / name for name in REGIONS}
    for name, region in REGIONS.items():
        run(data, runs[name], Config(epochs=1), list(range(5)), 1, region)
    names = make_job(data, runs).run(tmp_path / "heat", "T4")
    assert names == ["brain.npy", "hippocampus.npy"]
    for name, region in REGIONS.items():
        heat = np.load(tmp_path / "heat" / f"{name}.npy")
        assert heat.shape == region.pad(np.zeros((16, 8, 8))).shape
        assert heat.min() >= 0
        assert heat.max() == 1
