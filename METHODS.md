# Yöntemler

Veri ve değerlendirme sırasında dikkat edilmesi gerekenler.

## Veri seçimi

- Kaggle'daki 4 sınıflı set (Non / Very Mild / Mild / Moderate) kullanılmaz. Aynı hastanın kesitleri hem eğitime hem teste düşebildiği için sonuçları yanıltıcıdır, "Moderate" sınıfında da çok az hasta vardır.

## Veri bölme

- Eğitim, doğrulama ve test ayrımı kesite veya taramaya göre değil, **hastaya göre** yapılır.
- Bir hastanın bütün kesitleri ve farklı tarihli taramaları aynı bölümde kalır.

## Metrikler

- Sınıflar dengesiz olduğu için accuracy tek başına yeterli değildir.
- Yanında balanced accuracy, AUC ve sınıf bazında duyarlılık (sensitivity) da raporlanır.
