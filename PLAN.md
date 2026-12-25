# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Durum:** İlk 3D CNN karşılaştırma modeliyle aynı düzeyde kaldı. Yeni mimarinin (517 bin parametre) ve genişletilmiş verinin kodu hazır, verinin hazırlanması ve modelin eğitilmesi bekleniyor
- **Hedef:** Hafif kalarak karşılaştırma modelini açık farkla geçen, yüksek doğruluk (accuracy) veren bir model

## Veri

- **Kaynak:** Radiata (OASIS-1 ve OASIS-2), BrainLat ve dış test için Zenodo 3935636, hepsi 60 yaş ve üstü
- **Öncelik:** Başvuru istemeyen, herkese açık veriler
- **İleride:** MCI etiketi için ADNI (başvuru gerektirir)

## Girdi

- **Ana seçenek:** 3D MRI taramasından kesilen, iki hipokampusu ve çevresini içeren sabit bir kutu
- **Karşılaştırma:** Aynı model tüm beyinle de eğitilir, daha iyi sonuç veren seçilir. Verisi hazırlık sırasında 3 mm çözünürlükte kaydedilir (`brains.npy`)

## Sınıflandırma

1. **CN vs AD (şimdiki aşama):** Veri hattının ve modelin çalıştığı daha kolay olan bu görevle doğrulanır.
2. **CN / MCI / AD (ileride):** Aynı model üç sınıfa genişletilir, asıl hedef budur. Radiata'da MCI olmadığı için ADNI verisini bekler.

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
