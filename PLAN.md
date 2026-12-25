# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Framework:** PyTorch
- **Mimari:** Modern mimarili bir CNN
- **Hedef:** Hafif ama yüksek doğruluk (accuracy) veren bir model

## Sınıflandırma

1. **CN vs AD:** Veri hattının ve modelin çalıştığı daha kolay olan bu görevle doğrulanır.
2. **CN / MCI / AD:** Aynı model üç sınıfa genişletilir, asıl hedef budur.

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
