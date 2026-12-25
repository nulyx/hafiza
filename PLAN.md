# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Durum:** Yeni 3D CNN (AUC 0,820) karşılaştırma modelinin (0,778) önünde, ama fark henüz kesin değil
- **Hedef:** Hafif kalarak karşılaştırma modelini açık farkla geçen, yüksek doğruluk (accuracy) veren bir model

## Veri

- **Kaynak:** Radiata (OASIS-1 ve OASIS-2), BrainLat ve dış test için Zenodo 3935636, hepsi 60 yaş ve üstü
- **Öncelik:** Başvuru istemeyen, herkese açık veriler
- **İleride:** MCI etiketi için ADNI (başvuru gerektirir)

## Girdi

- **Ana seçenek:** 3D MRI taramasından kesilen, iki hipokampusu ve çevresini içeren sabit bir kutu
- **Karşılaştırma:** Aynı model tüm beyinle de eğitilir, daha iyi sonuç veren seçilir. Verisi hazırlık sırasında 3 mm çözünürlükte kaydedilir (`brains.npy`)
- **İsim:** Tüm beyne bakan modele geçilirse HAFIZA'nın açılımı "**H**acimsel **A**trofi **F**arkındalığı için **İ**leri **Z**ekâ **A**nalizi" olur, kutu kalırsa "Hipokampal" aynen kalır

## Sınıflandırma

1. **CN vs AD (şimdiki aşama):** Veri hattının ve modelin çalıştığı daha kolay olan bu görevle doğrulanır.
2. **CN / MCI / AD (ileride):** Aynı model üç sınıfa genişletilir, asıl hedef budur. Radiata'da MCI olmadığı için ADNI verisini bekler.

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
