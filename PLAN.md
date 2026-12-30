# Plan

Eklenmesi planlanan özellikler. Tamamlananlar buradan silinip `DEVLOG.md` dosyasına yazılır.

## Model

- **Hedef:** Hafif kalarak karşılaştırma modelini açık farkla geçen, yüksek doğruluk (accuracy) veren bir model
- **Yayın:** Eğitilmiş güncel hipokampus ve bütün beyin modelleri (5'er kat) özet sonuçlarıyla GitHub Releases'a `v0.2.0` olarak eklenir. Dosyalar eğitimin yapıldığı bilgisayarda `data/runs/hippocampus` ve `data/runs/brain` klasörlerindedir, kişi bazındaki `predictions.csv` yüklenmez

## Ön eğitim

- **Durum:** Kod ve komutlar hazır (`prepare_pretrain.py`, `pretrain_hippocampus.py`, `pretrain_brain.py`, `--pretrained auto`). Precision Aging (ds007522) katılım ölçütünde demans/bellek kaybı tanısı olmaması şartı doğrulandı
- **Sıradaki adım:** Colab'da `scripts/data/prepare_pretrain.py` ile `data/pretrain` hazırlanır, ardından hem hipokampus hem bütün beyin ön eğitilip `--pretrained auto` ile Alzheimer ince ayarı yapılır
- **Ölçüm:** Ön eğitimli ve ön eğitimsiz modeller aynı kişilerde ve aynı katlarda karşılaştırılır, seçim doğrulama verisine göre yapılır

## Özellik bazlı birleştirme (Seçenek B)

- **Durum:** Kod ve komutlar hazır (`train_stack_hippocampus.py`, `train_stack_brain.py`, `test_stack_*.py`)
- **Sıradaki adım:** Güncel hipokampus ve bütün beyin modelleri Colab'da eğitildikten sonra yerelde stacking eğitilip yalnızca görüntü, karşılaştırma modeli ve birleşik model (`yaş + cinsiyet + kafa hacmi` ve `+ sıvı oranı`) aynı katlarda karşılaştırılır
- **Dikkat:** Dış testte hastalar sağlıklılardan biraz daha yaşlı olduğu için karar yalnızca doğrulama katına bakılarak verilir

## Diğer fikirler

- **Yeni hasta verisi:** [MIRIAD](https://www.ucl.ac.uk/brain-sciences/ion/research/research-centres/dementia-research-centre/research-clinical-trials/minimal-interval-resonance-imaging-alzheimers-disease-miriad) (46 hasta, 23 sağlıklı) üyelik ister. Açık verilerde işe yarayan yeni hasta bulunamadı
- **Hız:** Sonraki eğitimde `--gpu L4` denenir ve T4 ile süresi karşılaştırılır

## Üç sınıf

- **CN / MCI / AD:** Aynı model üç sınıfa genişletilir, asıl hedef budur
- **Veri:** Elimizdeki verilerde MCI yok, ADNI gerekir (başvuru ister). Diğer işlerde başvurusuz, herkese açık verilere öncelik verilir

CN: bilişsel olarak normal, MCI: hafif bilişsel bozukluk, AD: Alzheimer
