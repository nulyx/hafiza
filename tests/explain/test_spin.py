import numpy as np
from PIL import Image

from hafiza.explain import spin


def test_heat_is_drawn_where_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(spin, "SIZE", 60)
    monkeypatch.setattr(spin, "DEPTH", 60)
    monkeypatch.setattr(spin, "FRAMES", 4)
    volume, heat = np.zeros((24, 24, 24)), np.zeros((24, 24, 24))
    volume[4:20, 4:20, 4:20] = 1
    # Low voxel numbers are on the right side of the head.
    heat[4:8, 10:14, 10:14] = 1
    frames = list(spin.draw_frames(volume, heat))
    first = np.asarray(frames[0]).astype(int)
    assert first.shape == (60, 120, 3)
    red = first[:, 60:, 0] - first[:, 60:, 2]
    # The first picture is seen from behind, so right is on the right.
    assert np.average(np.arange(60), weights=(red > 80).sum(axis=0)) > 35
    assert abs(first[:, :60, 0] - first[:, :60, 2]).max() < 10
    spin.save_gif(frames, tmp_path / "views/brain.gif")
    with Image.open(tmp_path / "views/brain.gif") as picture:
        assert picture.n_frames == 4
