import tarfile

import pytest

from hafiza.remote import job as module
from hafiza.remote.colab import ColabError, Session
from hafiza.remote.job import Job, JobError

# Stands in for the real programs, which are too heavy for these tests.
PROGRAM = """
import pathlib, sys
from hafiza.progress import tqdm
def main():
    print("hello from Colab")
    if "fail" in sys.argv:
        sys.exit("something broke")
    for title in ("first", "second"):
        for _ in tqdm(range(40), desc=title, unit="scan"):
            pass
    pathlib.Path("out").mkdir()
    pathlib.Path("out/large.bin").write_bytes(bytes(range(256)) * 50)
    pathlib.Path("out/runs.txt").write_text("done")
"""


@pytest.fixture
def make_job(machine, tmp_path, monkeypatch):
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)

    def pack(target, data_dir, images):
        with tarfile.open(target, mode="w:gz") as archive:
            archive.add(program, "src/demo.py")
            archive.add(module.__file__.replace("remote/job.py", ""), "src/hafiza")

    monkeypatch.setattr(module, "pack_source", pack)
    return lambda *arguments, **options: Job(
        Session("demo"), "demo", "out", list(arguments), **options
    )


def test_results_arrive_even_with_a_lost_connection(make_job, machine, tmp_path, capsys):
    (machine / "fail_upload").touch()
    (machine / "fail_download").touch()
    output = tmp_path / "result"
    output.mkdir()
    (output / "mine.txt").write_text("keep")
    names = make_job(packages=("pytest>=8.0",)).run(output, "T4")
    assert names == ["large.bin", "runs.txt"]
    assert (output / "large.bin").read_bytes() == bytes(range(256)) * 50
    assert sorted(path.name for path in output.iterdir()) == ["large.bin", "mine.txt", "runs.txt"]
    assert not (machine / "open").exists()
    shown = capsys.readouterr()
    assert "hello from Colab" in shown.out
    # The bars of the program on Colab are drawn on this computer.
    assert "first: 100%" in shown.err
    assert "second: 100%" in shown.err


def test_error_is_shown_and_the_session_closed(make_job, machine, tmp_path):
    with pytest.raises(JobError, match="something broke"):
        make_job("fail").run(tmp_path / "result", "T4")
    assert not (machine / "open").exists()


def test_running_job_is_followed_and_not_started_again(make_job, machine, tmp_path):
    job = make_job()
    job.begin("T4")
    job.start()
    assert job.is_started()
    job.run(tmp_path / "result", "T4")
    calls = (machine / "calls.txt").read_text().split()
    assert calls.count("new") == 1
    assert not make_job().is_started()


def test_session_stays_open_when_the_results_cannot_be_saved(
    make_job, machine, tmp_path, monkeypatch
):
    def fail(*arguments):
        raise ColabError("disk problem")

    monkeypatch.setattr(module, "fetch", fail)
    with pytest.raises(ColabError):
        make_job().run(tmp_path / "result", "T4")
    assert (machine / "open").exists()


def test_session_is_closed_when_the_upload_is_stopped(make_job, machine, tmp_path, monkeypatch):
    def fail(*arguments):
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "send", fail)
    with pytest.raises(KeyboardInterrupt):
        make_job().run(tmp_path / "result", "T4")
    assert not (machine / "open").exists()
