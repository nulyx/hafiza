import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from hafiza.data.folds import split_scans
from hafiza.training.fold import Config, pick_one_scan_per_person, train_fold


def test_every_person_is_picked_exactly_once():
    people = np.array(["a", "a", "a", "b", "c", "c"])
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(50):
        rows = pick_one_scan_per_person(people, rng)
        assert sorted(people[rows]) == ["a", "b", "c"]
        seen.update(rows.tolist())
    assert seen == set(range(6))


@pytest.mark.model
def test_training_learns_an_obvious_difference():
    torch.set_num_threads(2)
    scans = pd.DataFrame(
        {
            "person_id": [f"p{number}" for number in range(50)],
            "label": ["AD", "CN"] * 25,
            "fold": [number // 2 % 5 for number in range(50)],
        }
    )
    crops = torch.randn(50, 1, 16, 8, 8) * 0.2
    crops[::2, :, 2:6, 2:6, 2:6] += 2
    seen = []
    config = Config(epochs=12, warmup_epochs=2, learning_rate=3e-3, ema_decay=0.8)
    result = train_fold(crops, scans, 0, config, external=crops[:6], on_epoch=seen.append)
    test = split_scans(scans, 0)[2]
    assert result.probability.shape == (len(test),)
    assert roc_auc_score(test["label"] == "AD", result.probability) > 0.9
    assert result.external_probability.shape == (6,)
    assert seen == result.history
