import tomllib
from pathlib import Path

import pytest

from hafiza.data import download
from hafiza.remote.prepare import PACKAGES, confirm_replacing, make_job


def test_packages_match_the_project():
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    assert set(PACKAGES) <= set(project["project"]["dependencies"])


def test_job_uses_options_that_the_program_knows(monkeypatch, tmp_path):
    seen = {}
    for source in (download.brainlat, download.radiata, download.zenodo):
        monkeypatch.setattr(source, "download", lambda: [])
    monkeypatch.setattr(download.prepare, "prepare", lambda **options: seen.update(options))
    monkeypatch.setattr(download.prepare, "summarize", lambda: "")
    monkeypatch.setattr("sys.argv", ["download", *make_job().arguments])
    download.main()
    assert seen == {"all_cores": True}
    monkeypatch.setattr("sys.argv", ["download", "--unknown"])
    with pytest.raises(SystemExit):
        download.main()


@pytest.mark.parametrize(("answer", "expected"), [("e", True), ("Evet", True), ("", False)])
def test_existing_data_is_only_replaced_after_a_yes(
    tmp_path, monkeypatch, capsys, answer, expected
):
    assert confirm_replacing(tmp_path)
    (tmp_path / "scans.csv").touch()
    monkeypatch.setattr("builtins.input", lambda question: answer)
    assert confirm_replacing(tmp_path) is expected
    assert "zaten var" in capsys.readouterr().out
