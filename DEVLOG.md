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
- Hafif 3D CNN ve eğitim döngüsü eklendi (`python -m hafiza.training.run`): ConvNeXt tarzı, 252.289 parametre.
- Google Colab'da eğitim eklendi (`python -m hafiza.remote.colab`): veri parçalar halinde yüklenir, sonuçlar geri indirilir.
- İlk 3D CNN eğitildi: 5 kat, her katta 3 tekrar, T4 üzerinde 15 model. Balanced accuracy 0,699 (sapma 0,079), AUC 0,791 (sapma 0,065). Karşılaştırma modelinden anlamlı biçimde iyi değil. Modeller `v0.1.0` sürümünde.
