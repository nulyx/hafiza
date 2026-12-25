# Geliştirme Günlüğü

Eklenen özellikler, en yeni tarih üstte.

## 2026-12-25

- Proje iskeleti oluşturuldu: `src`, `tests`, `docs`, `data` klasörleri ile `AGENTS.md`, `DEVLOG.md`, `PLAN.md`.
- `pyproject.toml` ve `src/hafiza` paketi eklendi: Python 3.12+, `torch`, `numpy`, `nibabel`, geliştirme için `pytest`.
- Gerekli kütüphaneler, `ruff` ve GitHub Actions kontrolleri (`ruff`, `pytest`) eklendi.
- Radiata indirme kodu eklendi (`python -m hafiza.data.radiata`): 60 yaş ve üstü 571 OASIS taraması, 1,2 GB.
- Tekrar eden kişileri bulan kod eklendi (`python -m hafiza.data.prepare`): 348 kimlik 239 kişiye indi, sonuç `data/processed/scans.csv` dosyasında.
