# Yöntemler

Veri ve değerlendirme sırasında dikkat edilmesi gerekenler.

## Veri seçimi

- Kaggle'daki 4 sınıflı set (Non / Very Mild / Mild / Moderate) kullanılmaz. Aynı hastanın kesitleri hem eğitime hem teste düşebildiği için sonuçları yanıltıcıdır, "Moderate" sınıfında da çok az hasta vardır.

- BrainLat'ta bazı cihazlarda neredeyse sadece hastalar çekilmiştir (örneğin bir cihazda 53 hasta, 0 sağlıklı). Model böyle veride hastalığı değil cihazı öğrenir. Bu yüzden bir cihaz, 60 yaş üstünde her iki gruptan en az 10 kişi varsa kullanılır.
- Yeni taramalar Radiata'dan farklı araçlarla işlenir. Bu fark iki sınıfta da aynı olduğu için etiketi ele vermez, ama sonuçlar veri setine göre ayrı ayrı da raporlanır.
- Ortalama Radiata beynine benzerliği 0,6'nın altında kalan taramalar hatalı hizalanmış sayılır ve elenir. Radiata'da en düşük değer 0,67'dir.

## Dış test

- Zenodo verisi (İspanya'da tek bir hastane, 52 kişi) eğitimde, model seçiminde ve ayarlarda **hiçbir zaman** kullanılmaz.
- Sonuca bakıp modeli değiştirmek de seçim sayılır. Bu yüzden dış test sonucu ayar yapmak için kullanılmaz.
- Buradaki hastalar OASIS'tekilerden daha ileri evrededir ve sağlıklılardan daha yaşlıdır (ortalama 79'a karşı yaklaşık 76). Yüksek bir sonuç tek başına başarı kanıtı değildir, aynı kişilerdeki karşılaştırma modeliyle birlikte okunur.

## Veri bölme

- Eğitim, doğrulama ve test ayrımı kesite veya taramaya göre değil, **hastaya göre** yapılır.
- Bir hastanın bütün kesitleri ve farklı tarihli taramaları aynı bölümde kalır.
- OASIS-1 ve OASIS-2'de 109 ortak kişi vardır. Bölme `participant_id` ile değil, `data/processed/scans.csv` içindeki `person_id` ile yapılır.
- BrainLat'ta da tekrar vardır: 193 ve 262 numaralar aynı kişidir, 121 ve 123 numaralarda ise aynı görüntü farklı yaş ve cinsiyetle kayıtlıdır. Bunlar tek kişi sayılır.
- Tekrar eden kişiler her merkezin kendi içinde aranır. Aynı cihazdan çıkan taramalar birbirine benzediği için merkezler birlikte arandığında farklı kişiler karışabilir.
- Radiata'nın hazır bölmesi kullanılmaz, çünkü 33 kişi birden fazla bölümde yer alır.
- 5 katlı çapraz doğrulama yapılır. Katlar kişiye göre ayrılır, veri seti, tanı ve cinsiyete göre dengelenir (`fold` sütunu).
- Her turda bir kat test, bir sonraki kat doğrulama, kalan üç kat eğitim içindir. Model seçimi sadece doğrulama katına bakılarak yapılır.
- 3D CNN her katta 1 kez eğitilir, toplam 5 model. Dış testte beşinin ortalaması alınır.
- `v0.1.0` her katta 3 kez eğitilmişti. Tek eğitimde sonuç şansa biraz daha açıktır, son karşılaştırmada `--seeds 3` kullanılabilir.

## Metrikler

- Sınıflar dengesiz olduğu için accuracy tek başına yeterli değildir.
- Yanında balanced accuracy, AUC ve sınıf bazında duyarlılık (sensitivity) da raporlanır.
- Her kişi sonuca eşit ağırlıkla katılır, çok taraması olan kişiler daha fazla sayılmaz.
- 3D CNN, aynı veride ve aynı katlarda karşılaştırma modelini geçmelidir. Veri değişince karşılaştırma modeli de yeniden ölçülür. Katlar arası sapmadan küçük farklar iyileşme sayılmaz.
