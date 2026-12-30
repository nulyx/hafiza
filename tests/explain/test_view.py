import numpy as np
import pandas as pd
import pytest

from hafiza.data.region import HIPPOCAMPUS
from hafiza.explain.figure import draw, save
from hafiza.explain.view import choose_scan, find_models, make_title, newest_run


def test_hot_spot_is_drawn_at_the_right_place(tmp_path):
    crop = np.full((64, 48, 40), 0.8, np.float16)
    heat = np.zeros(crop.shape, np.float32)
    # Low voxel numbers are on the right side of the body, which is positive in MNI space.
    heat[8:14, 20:26, 10:16] = 1
    figure = draw(crop, heat, "title", HIPPOCAMPUS)
    hottest = figure.data[-1]
    assert np.mean(hottest.x) == pytest.approx(31.5, abs=1)
    assert np.mean(hottest.y) == pytest.approx(-23.5, abs=1)
    assert np.mean(hottest.z) == pytest.approx(-22.5, abs=1)
    assert np.ptp(figure.data[0].x) == pytest.approx(96, abs=1.5)
    save(figure, tmp_path / "views/scan.html")
    assert "Modele giren" in (tmp_path / "views/scan.html").read_text()


def test_empty_map_can_be_drawn():
    crop = np.full((16, 16, 16), 0.8)
    assert len(draw(crop, np.zeros(crop.shape), "title", HIPPOCAMPUS).data) == 2


def test_only_models_that_never_saw_the_person_are_used(tmp_path):
    for date in ("2026-01-01-1000", "2026-02-01-1000", "cnn"):
        (tmp_path / date).mkdir()
        for fold in range(5):
            (tmp_path / date / f"fold{fold}_seed0.pt").touch()
    # An incomplete newer run with only fold 0 must be ignored.
    (tmp_path / "2026-03-01-1000").mkdir()
    (tmp_path / "2026-03-01-1000/fold0_seed0.pt").touch()
    run = newest_run(tmp_path)
    assert run.name == "2026-02-01-1000"
    assert [p.name for p in find_models(run, pd.Series({"fold": 3}))] == ["fold3_seed0.pt"]
    assert len(find_models(run, pd.Series({"label": "AD"}))) == 5


def test_scan_choice_and_title():
    scans = pd.DataFrame({"label": ["AD", "CN", "CN"]})
    assert choose_scan(scans, None, "AD") == 0
    assert choose_scan(scans, 2, None) == 2
    with pytest.raises(ValueError, match="between 0 and 2"):
        choose_scan(scans, 3, None)
    title = make_title(scans.loc[1], 0.8)
    assert "Alzheimer (AD)</b>, %80" in title
    assert "Sağlıklı (CN) (yanlış)" in title
