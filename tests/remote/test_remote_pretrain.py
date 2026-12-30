import pytest

from hafiza.data.region import BRAIN, HIPPOCAMPUS
from hafiza.remote.prepare_pretrain import make_job as make_prepare_job
from hafiza.remote.pretrain import make_job as make_pretrain_job
from hafiza.remote.pretrain import newest_pretrained
from hafiza.remote.train import make_job as make_train_job
from hafiza.remote.train import resolve_pretrained
from hafiza.training.pretrain import PRETRAIN_FILE


def test_pretrain_jobs_and_checkpoint_resolution(tmp_path):
    prep = make_prepare_job()
    assert prep.module == "hafiza.data.pretrain"
    assert prep.results == "data/pretrain"

    for region in (HIPPOCAMPUS, BRAIN):
        job = make_pretrain_job(tmp_path, epochs=50, region=region, seed=2)
        assert job.module == "hafiza.training.pretrain"
        assert job.images == (region.file,)
        assert "age" in job.columns
        assert region.name in job.arguments

    run1 = tmp_path / "pretrain_brain/2026-12-28-1000"
    run2 = tmp_path / "pretrain_brain/2026-12-29-1000"
    run1.mkdir(parents=True)
    run2.mkdir(parents=True)
    (run1 / PRETRAIN_FILE).touch()
    (run2 / PRETRAIN_FILE).touch()
    assert newest_pretrained(BRAIN, tmp_path) == run2 / PRETRAIN_FILE
    assert resolve_pretrained("auto", BRAIN, tmp_path) == run2 / PRETRAIN_FILE
    assert resolve_pretrained(str(run1), BRAIN, tmp_path) == run1 / PRETRAIN_FILE

    train_job = make_train_job(
        tmp_path, epochs=10, seeds=1, region=BRAIN, pretrained=run2 / PRETRAIN_FILE
    )
    assert train_job.files == {"pretrained.pt": run2 / PRETRAIN_FILE}
    assert "--pretrained" in train_job.arguments

    with pytest.raises(FileNotFoundError):
        resolve_pretrained(str(tmp_path / "missing.pt"), BRAIN, tmp_path)
