# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Hedef:** Hafif kalarak karşılaştırma modelini açık farkla geçen, yüksek doğruluk (accuracy) veren bir model
- **Yayın:** Eğitilmiş güncel hipokampus ve bütün beyin modelleri (5'er kat) özet sonuçlarıyla GitHub Releases'a `v0.2.0` olarak eklenir. Dosyalar eğitimin yapıldığı bilgisayarda `data/runs/hippocampus` ve `data/runs/brain` klasörlerindedir, kişi bazındaki `predictions.csv` yüklenmez

## Ön eğitim

- **Fikir:** Model önce 60 yaş üstü, ağırlıkla sağlıklı kişilerde yaş tahmini öğrenir, sonra aynı ağırlıklarla Alzheimer eğitimine geçer
- **Veri (üyeliksiz, CC0):** [Precision Aging Network](https://openneuro.org/datasets/ds007522) (796 kişi, 7,8 GB) ve [Dallas Lifespan](https://openneuro.org/datasets/ds004856) (298 kişi, 2,1 GB), kişi başına bir T1
- **Hazırlık:** Colab'da indirilip işlenir (tahminen 2 saat + indirme), bilgisayara sadece işlenmiş veri iner
- **Önce kontrol:** Precision Aging'in kişi listesinde tanı sütunu yok, kişilerin sağlıklı olup olmadığı doğrulanır
- **Dikkat:** Bu kişiler Alzheimer eğitimine "sağlıklı" diye eklenmez, yoksa model hastalığı değil cihaz farkını öğrenir
- **Ölçüm:** Ön eğitimli ve ön eğitimsiz model aynı kişilerde ve aynı katlarda karşılaştırılır, seçim doğrulama verisine göre yapılır

## Karşılaştırma verilerini modele ekleme

- **Fikir:** Hipokampus 3D CNN modelinin son katmanlarına (sağ-sol özet vektörünün birleştirildiği karar katmanına) karşılaştırma modeline giren tablo verilerini de eklemek
- **Veriler:** Yaş, cinsiyet, kafa içi hacmi ve kutudaki sıvı oranı (sıvı oranının zaten görüntüden okunup okunmadığını görmek için sıvı oranı olmadan da denenebilir)
- **Yöntem:** Tablo verileri her katta yalnızca eğitim verisinin ortalaması ve sapmasıyla ölçeklenir, son karar katmanından önce görüntü özellikleriyle birleştirilir. Colab eğitimine gönderilen tabloya bu sütunlar da eklenir
- **Dikkat:** Dış testte hastalar sağlıklılardan biraz daha yaşlı olduğu için yaş bilgisi sonucu yapay olarak yükseltebilir; karar yalnızca doğrulama katına bakılarak verilir
- **Ölçüm:** Yalnızca görüntüyle çalışan hipokampus modeli, karşılaştırma modeli ve birleşik model aynı kişilerde ve aynı katlarda karşılaştırılır

## Diğer fikirler

- **Yeni hasta verisi:** [MIRIAD](https://www.ucl.ac.uk/brain-sciences/ion/research/research-centres/dementia-research-centre/research-clinical-trials/minimal-interval-resonance-imaging-alzheimers-disease-miriad) (46 hasta, 23 sağlıklı) üyelik ister. Açık verilerde işe yarayan yeni hasta bulunamadı
- **Hız:** Sonraki eğitimde `--gpu L4` denenir ve T4 ile süresi karşılaştırılır

## Üç sınıf

- **CN / MCI / AD:** Aynı model üç sınıfa genişletilir, asıl hedef budur
- **Veri:** Elimizdeki verilerde MCI yok, ADNI gerekir (başvuru ister). Diğer işlerde başvurusuz, herkese açık verilere öncelik verilir

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
