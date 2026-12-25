# HAFIZA

**H**ipokampal **A**trofi **F**arkındalığı için **İ**leri **Z**ekâ **A**nalizi

HAFIZA, beyin MRI taramalarına bakarak Alzheimer hastalığını tespit etmeyi amaçlayan bir derin öğrenme projesidir. Hedef, hafif ama yüksek doğruluk veren modern bir 3D CNN geliştirmektir.

> **Durum:** Proje başlangıç aşamasında, henüz eğitilmiş bir model yok.

> **Uyarı:** Bu proje araştırma ve eğitim amaçlıdır. Tıbbi teşhis için kullanılamaz.

## Yaklaşım

Hipokampus, hafızayla ilgili bir beyin bölgesidir ve Alzheimer'da erken küçülen yapılardan biridir. Model bu yüzden öncelikle iki hipokampusu ve çevresini içeren 3D bir kesime bakar. Aynı model tüm beyinle de eğitilip karşılaştırılacaktır.

Sınıflandırma iki aşamada ilerler:

1. **CN vs AD:** sağlıklı ve Alzheimer ayrımı
2. **CN / MCI / AD:** hafif bilişsel bozukluğun (MCI) da eklendiği asıl hedef

## Veri

Kullanılması planlanan setler:

- **1. aşama:** [Radiata brain-structure](https://huggingface.co/datasets/radiata-ai/brain-structure) setindeki OASIS-1 ve OASIS-2 taramaları
- **2. aşama:** MCI etiketi içerdiği için [ADNI](https://adni.loni.usc.edu/) (başvuru gerekiyor)

Veriler bu depoda bulunmaz, `data/` klasörünün içeriği git'e eklenmez. Her veri seti kendi kullanım şartlarına tabidir.

## Kurulum

Python 3.12 veya üstü gerekir.

```bash
git clone https://github.com/nulyx/hafiza.git
cd hafiza
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev]"
```

NVIDIA ekran kartı kullanılacaksa `torch` satırı atlanır, son komut GPU destekli sürümü kurar.

## Geliştirme

```bash
.venv/bin/ruff check .
.venv/bin/ruff format .
.venv/bin/pytest
```

Aynı kontroller `main` dalına her push'ta ve pull request'lerde GitHub Actions üzerinde de çalışır.

## Klasörler

- `src/hafiza/`: proje kodları
- `tests/`: testler
- `docs/`: dokümanlar
- `data/`: veriler (sadece yerelde)

## Belgeler

- [PLAN.md](PLAN.md): planlanan özellikler
- [DEVLOG.md](DEVLOG.md): eklenen özellikler
- [METHODS.md](METHODS.md): veri ve değerlendirme yöntemleri
- [AGENTS.md](AGENTS.md): proje kuralları
