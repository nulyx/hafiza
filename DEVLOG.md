# Geliştirme Günlüğü

Eklenen özellikler, en yeni tarih üstte.

## 2026-12-26

- Veri hazırlığı Colab'a taşındı (`python -m hafiza.remote.prepare`): taramalar T4 ekran kartlı makinede indirilip işlenir, bilgisayara sadece işlenmiş veri 5 MB'lık parçalarla iner. İlk gerçek çalıştırmada tarama başına yaklaşık 6 saniye sürdü.
- Beyin hizalama ekran kartında çalışacak şekilde yeniden yazıldı. Denenen 11 taramanın 10'unda benzerlik eskisinden yüksek, birinde 0,002 düşük.
- Tüm beyin de 3 mm çözünürlükte kaydedilir, ileride kutuyla karşılaştırmak için.
- Tekrar eden kişiler artık her merkezin kendi içinde aranır. Eski yöntem BrainLat'ın Kolombiya kısmında farklı 13 kişiyi başkalarıyla birleştiriyordu. Tablolar görüntüler değişmeden yenilenebilir (`scripts/data/prepare_data.py --only-tables`).
- Veri 444 kişiye çıktı (237 AD, 221 CN etiketi) ve 52 kişilik dış test eklendi. Karşılaştırma modeli yeni veride: balanced accuracy 0,703, AUC 0,778.
- Yeni 3D CNN eğitildi (5 model): balanced accuracy 0,734, AUC 0,820. Karşılaştırma modeline göre AUC farkının %95 aralığı -0,002 ile 0,085. Dış testte AUC 0,871 (karşılaştırma 0,795).
- 3D görüntüleyici eklendi (`python -m hafiza.explain.view`): modele giren kısım ve kararı etkileyen yerlerin gradyana dayalı ısı haritası.
- Bütün komutlar `scripts/` klasöründe toplandı, eski `python -m hafiza...` komutları kaldırıldı: veri hazırlama, üç eğitim ve iki 3D görüntüleyici. Veri zaten varsa hazırlama komutu önce sorar.
- Bütün beyne bakan modelin eğitimi ve görüntüleyicisi eklendi (3 mm, aynı mimari).
- `scripts/test/test_all.py` eklendi: karşılaştırma, hipokampus ve bütün beyin modellerini Colab'da test edip tek tabloda gösterir.
- Komutlar `scripts/data`, `scripts/train` ve `scripts/test` klasörlerine ayrıldı. Her model için ayrı test komutu eklendi, karşılaştırma modeli artık eğitilince kaydedilir.
- Bütün beyin modeli eğitildi (5 model, 70 dakika): balanced accuracy 0,656, AUC 0,743. Doğrulama hatası 5 katın hepsinde hipokampus modelinden yüksek.
- `test_all.py` ilk kez gerçek Colab'da çalıştı, üç modelin sonucu eğitim sonundakilerle birebir aynı çıktı.
- README'ye iki modelin dönen ısı haritaları eklendi (`scripts/test/make_gifs.py`). Beyin herkese açık MNI152 şablonudur, harita bütün kişilerin ortalamasıdır.
- 2.5D yedek planı bırakıldı.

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
- Model yenilendi: ConvNeXt V2 blokları, iki hipokampusu aynı ağla okuyan sağ-sol karşılaştırma ve bir dikkat katmanı, 517.186 parametre. Henüz eğitilmedi.
- BrainLat (209 kişi) ve Zenodo (52 kişi) eklendi. Üç veri seti tek komutla indirilip hazırlanır (`python -m hafiza.data.download`).
- Ham taramalar için işleme hattı eklendi: beyni ayırma, parlaklık düzeltme, standart konuma hizalama ve kalite kontrolü.
- Eğitim 15 modelden 5 modele indi (her kat için 1). İlerleme `tqdm` ile gösterilir.
- Colab eğitimi tek komut oldu (`python -m hafiza.remote.train`): oturumu açar, veriyi parça parça yükler, eğitir, modelleri indirir ve oturumu kapatır.
