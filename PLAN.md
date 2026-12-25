# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Framework:** PyTorch
- **Mimari:** Modern mimarili bir CNN
- **Hedef:** Hafif ama yüksek doğruluk (accuracy) veren bir model

## Veri

- **Kaynak:** Şimdilik sadece [Radiata brain-structure](https://huggingface.co/datasets/radiata-ai/brain-structure)
- **Seçim:** Sadece OASIS-1 ve OASIS-2 kısmı, 60 yaş ve üstü (571 tarama, en fazla 348 kişi)
- **Temizlik:** İki sette de bulunan kişiler görüntü benzerliğiyle bulunup tek kişi sayılır
- **İleride:** MCI etiketi için ADNI, son test için AIBL (ikisi de başvuru gerektirir)

## Girdi

- **Ana seçenek:** 3D MRI taramasından kesilen, iki hipokampusu ve çevresini içeren sabit bir kutu
- **Karşılaştırma:** Aynı model tüm beyinle de eğitilir, daha iyi sonuç veren seçilir
- **Yedek:** 3D model ezberlerse komşu kesitleri kanal olarak alan, önceden eğitilmiş hafif bir 2D CNN (2.5D)

## Sınıflandırma

1. **CN vs AD (şimdiki aşama):** Veri hattının ve modelin çalıştığı daha kolay olan bu görevle doğrulanır.
2. **CN / MCI / AD (ileride):** Aynı model üç sınıfa genişletilir, asıl hedef budur. Radiata'da MCI olmadığı için ADNI verisini bekler.

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
