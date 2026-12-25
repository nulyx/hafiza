import json

from hafiza.progress import FILE_VARIABLE, tqdm


def test_bars_are_shared_only_when_asked(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    monkeypatch.setattr(tqdm, "_states", [])
    list(tqdm(range(3), desc="private"))
    assert not path.exists()
    monkeypatch.setenv(FILE_VARIABLE, str(path))
    list(tqdm(range(3), desc="scans", unit="scan"))
    with tqdm(total=10, desc="bytes", unit="B", unit_scale=True) as bar:
        bar.update(4)
        bar.set_postfix_str("part 1/2")
    first, second = json.loads(path.read_text())
    assert (first["title"], first["done"], first["total"]) == ("scans", 3, 3)
    assert (second["done"], second["unit"], second["note"]) == (4, "B", "part 1/2")
