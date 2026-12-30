import json

import numpy as np
import pandas as pd
import pytest
import torch

from hafiza.data.region import HIPPOCAMPUS
from hafiza.models.cnn import HippocampusNet, load_backbone
from hafiza.training.fold import Config, train_fold
from hafiza.training.pretrain import (
    PRETRAIN_FILE,
    PretrainConfig,
    run_pretrain,
    split_pretrain_people,
)


def test_pretrain_split_never_splits_a_person_across_train_and_val():
    scans = pd.DataFrame(
        {
            "person_id": [f"p{i // 2}" for i in range(40)],
            "cohort": ["PAN-A" if i < 20 else "DLBS" for i in range(40)],
            "age": [60.0 + (i % 20) for i in range(40)],
        }
    )
    train_rows, val_rows = split_pretrain_people(scans, val_fraction=0.2, seed=0)
    train_people = set(scans.iloc[train_rows]["person_id"])
    val_people = set(scans.iloc[val_rows]["person_id"])
    assert train_people.isdisjoint(val_people)
    assert len(train_rows) + len(val_rows) == len(scans)
    assert len(val_people) >= 2


@pytest.mark.model
def test_pretrain_saves_backbone_and_finetunes_into_fold(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    count = 30
    ages = np.linspace(60.0, 85.0, count, dtype=np.float32)
    scans = pd.DataFrame(
        {
            "person_id": [f"pre{i}" for i in range(count)],
            "cohort": ["PAN-A"] * 15 + ["DLBS"] * 15,
            "age": ages,
        }
    )
    pre_dir = tmp_path / "pretrain_data"
    pre_dir.mkdir()
    scans.to_csv(pre_dir / "scans.csv", index=False)
    crops = rng.normal(0.0, 0.2, size=(count, 16, 8, 8)).astype(np.float32)
    crops[:, 2:6, 2:6, 2:6] += ((ages - 72.5) / 10.0)[:, None, None, None]
    np.save(pre_dir / "crops.npy", crops.astype(np.float16))

    pre_out = tmp_path / "pretrain_run"
    summary = run_pretrain(
        pre_dir, pre_out, PretrainConfig(epochs=2, warmup_epochs=1), region=HIPPOCAMPUS
    )
    checkpoint = pre_out / PRETRAIN_FILE
    assert checkpoint.is_file()
    assert json.loads((pre_out / "results.json").read_text())["region"] == "hippocampus"
    assert summary["val_mae_years"] >= 0

    # Verify backbone loads cleanly while leaving the classification head untouched.
    model = HippocampusNet()
    head_before = model.head[2].weight.detach().clone()
    load_backbone(model, checkpoint)
    assert torch.equal(model.head[2].weight, head_before)

    # Incompatible checkpoint is rejected loudly.
    bad_path = tmp_path / "bad.pt"
    torch.save({"unknown.weight": torch.zeros(1)}, bad_path)
    with pytest.raises(ValueError, match="Incompatible pretrained checkpoint"):
        load_backbone(model, bad_path)

    # Fine-tune one fold using the pretrained backbone.
    ad_scans = pd.DataFrame(
        {
            "person_id": [f"p{i}" for i in range(40)],
            "label": ["AD", "CN"] * 20,
            "fold": [i // 2 % 5 for i in range(40)],
        }
    )
    ad_crops = torch.randn(40, 1, 16, 8, 8) * 0.2
    ad_crops[::2, :, 2:6, 2:6, 2:6] += 2.0
    result = train_fold(
        ad_crops,
        ad_scans,
        0,
        Config(epochs=3, warmup_epochs=1, freeze_epochs=1),
        pretrained=checkpoint,
    )
    assert result.validation_logit is not None
    assert result.test_logit is not None
    assert len(result.test_logit) == len(result.probability)
