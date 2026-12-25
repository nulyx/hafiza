# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Framework:** PyTorch
- **Mimari:** Modern mimarili bir CNN
- **Hedef:** Hafif ama yüksek doğruluk (accuracy) veren bir model

## Girdi

- **Ana seçenek:** 3D MRI taramasından kesilen, iki hipokampusu ve çevresini içeren sabit bir kutu
- **Karşılaştırma:** Aynı model tüm beyinle de eğitilir, daha iyi sonuç veren seçilir
- **Yedek:** 3D model ezberlerse komşu kesitleri kanal olarak alan, önceden eğitilmiş hafif bir 2D CNN (2.5D)

## Sınıflandırma

1. **CN vs AD:** Veri hattının ve modelin çalıştığı daha kolay olan bu görevle doğrulanır.
2. **CN / MCI / AD:** Aynı model üç sınıfa genişletilir, asıl hedef budur.

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
