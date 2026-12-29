# HAFIZA

**H**ipokampal **A**trofi **F**arkındalığı için **İ**leri **Z**ekâ **A**nalizi

Amaç: MRI verilerine bakarak Alzheimer tespit eden bir derin öğrenme modeli geliştirmek.

## Dosyalar

- `DEVLOG.md`: daha önce eklenen özellikler
- `PLAN.md`: eklenmesi planlanan özellikler
- `METHODS.md`: veri ve değerlendirmede uyulacak yöntemler
- `AGENTS.md`: bu dosya, kısa ve öz tutulur

## Kurallar

- **Dil:** Kodlar ve koddaki yorumlar İngilizce; dokümanlar, `.md` dosyaları ve raporlar Türkçe yazılır.
- **Yapı:** Proje modülerdir. Bir klasörde çok fazla dosya bulunmaz, dosyalar alt klasörlere bölünür.
- **Git:** Gerektiğini düşündüğünde commit at, gerektiğini düşündüğünde push at.
- **Sürüm:** `pyproject.toml` içindeki `version` gerekli görüldüğünde güncellenir. GitHub sürümü yayınlanırken ikisi aynı numara olur.
- **Yerelde model yok:** Bu bilgisayarda derin öğrenme modeli çalıştırma (eğitim, tahmin, deneme). Bilgisayar kaldırmıyor. Eğitim Colab'da yapılır ve kullanıcı başlatır.
- **Kontrol:** Gerekli gördüğünde `ruff check .`, `ruff format .` ve `pytest -m "not model"` çalıştır (`.venv` içinden). Model çalıştıran testler sadece GitHub Actions'ta çalışır.
