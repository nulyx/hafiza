# Yöntemler

Veri ve değerlendirme sırasında dikkat edilmesi gerekenler.

## Veri seçimi

- Kaggle'daki 4 sınıflı set (Non / Very Mild / Mild / Moderate) kullanılmaz. Aynı hastanın kesitleri hem eğitime hem teste düşebildiği için sonuçları yanıltıcıdır, "Moderate" sınıfında da çok az hasta vardır.

## Veri bölme

- Eğitim, doğrulama ve test ayrımı kesite veya taramaya göre değil, **hastaya göre** yapılır.
- Bir hastanın bütün kesitleri ve farklı tarihli taramaları aynı bölümde kalır.
- OASIS-1 ve OASIS-2'de 109 ortak kişi vardır. Bölme `participant_id` ile değil, `data/processed/scans.csv` içindeki `person_id` ile yapılır.
- Radiata'nın hazır bölmesi kullanılmaz, çünkü 33 kişi birden fazla bölümde yer alır.
- 5 katlı çapraz doğrulama yapılır. Katlar kişiye göre ayrılır, tanı ve cinsiyete göre dengelenir (`fold` sütunu).
- Her turda bir kat test, bir sonraki kat doğrulama, kalan üç kat eğitim içindir. Model seçimi sadece doğrulama katına bakılarak yapılır.
- 3D CNN her katta 3 farklı rastgele başlangıçla eğitilir, test tahmini üçünün ortalamasıdır.

## Metrikler

- Sınıflar dengesiz olduğu için accuracy tek başına yeterli değildir.
- Yanında balanced accuracy, AUC ve sınıf bazında duyarlılık (sensitivity) da raporlanır.
- Her kişi sonuca eşit ağırlıkla katılır, çok taraması olan kişiler daha fazla sayılmaz.
- 3D CNN, aynı katlarda karşılaştırma modelini (balanced accuracy 0,694, AUC 0,761) geçmelidir. Katlar arası sapmadan küçük farklar iyileşme sayılmaz.
