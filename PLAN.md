# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Durum:** İlk 3D CNN karşılaştırma modeliyle aynı düzeyde kaldı. Yeni mimari (517 bin parametre) ve genişletilmiş veri hazır, eğitilmesi bekleniyor
- **Hedef:** Hafif kalarak karşılaştırma modelini açık farkla geçen, yüksek doğruluk (accuracy) veren bir model

## Veri

- **Kaynak:** Radiata (OASIS-1 ve OASIS-2), BrainLat ve dış test için Zenodo 3935636, hepsi 60 yaş ve üstü
- **Öncelik:** Başvuru istemeyen, herkese açık veriler
- **Colab'da hazırlık:** Verileri indirme ve işleme de Google Colab'da yapılır, bilgisayara sadece işlenmiş veri iner. İlerleme şimdiki gibi `tqdm` çubuğuyla gösterilir
- **İleride:** MCI etiketi için ADNI (başvuru gerektirir)

## Girdi

- **Ana seçenek:** 3D MRI taramasından kesilen, iki hipokampusu ve çevresini içeren sabit bir kutu
- **Karşılaştırma:** Aynı model tüm beyinle de eğitilir, daha iyi sonuç veren seçilir
- **Yedek:** 3D model ezberlerse komşu kesitleri kanal olarak alan, önceden eğitilmiş hafif bir 2D CNN (2.5D)

## Sınıflandırma

1. **CN vs AD (şimdiki aşama):** Veri hattının ve modelin çalıştığı daha kolay olan bu görevle doğrulanır.
2. **CN / MCI / AD (ileride):** Aynı model üç sınıfa genişletilir, asıl hedef budur. Radiata'da MCI olmadığı için ADNI verisini bekler.

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
