# Geliştirme Günlüğü

Eklenen özellikler, en yeni tarih üstte.

## 2026-12-25

- Proje iskeleti oluşturuldu: `src`, `tests`, `docs`, `data` klasörleri ile `AGENTS.md`, `DEVLOG.md`, `PLAN.md`.
- `pyproject.toml` ve `src/hafiza` paketi eklendi: Python 3.12+, `torch`, `numpy`, `nibabel`, geliştirme için `pytest`.
- Gerekli kütüphaneler, `ruff` ve GitHub Actions kontrolleri (`ruff`, `pytest`) eklendi.
- Radiata indirme kodu eklendi (`python -m hafiza.data.radiata`): 60 yaş ve üstü 571 OASIS taraması, 1,2 GB.
- Tekrar eden kişileri bulan kod eklendi (`python -m hafiza.data.prepare`): 348 kimlik 239 kişiye indi, sonuç `data/processed/scans.csv` dosyasında.
- Hipokampus kesimi eklendi: MNI koordinatlarına göre sabit kutu, 64×48×40 voksel (96×72×60 mm). Kesimler `data/processed/crops.npy` dosyasında.
- Kişiye göre 5 katlı bölme eklendi, `scans.csv` içindeki `fold` sütununda.
- Ortak metrikler ve karşılaştırma modeli eklendi (`python -m hafiza.baseline.run`): yaş, cinsiyet, kafa içi hacmi ve sıvı oranıyla lojistik regresyon. 5 kat ortalaması: balanced accuracy 0,694, AUC 0,761.
