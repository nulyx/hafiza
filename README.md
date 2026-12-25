<div align="center">

<img src="docs/banner.svg" alt="HAFIZA" width="100%">

**H**ipokampal **A**trofi **F**arkındalığı için **İ**leri **Z**ekâ **A**nalizi<br>
Beyin MRI taramalarına bakarak Alzheimer'ı tespit etmeyi amaçlayan derin öğrenme projesi.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-e8b26a?style=flat-square&labelColor=1e1e24&logo=python&logoColor=e8b26a)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-e06c75?style=flat-square&labelColor=1e1e24&logo=pytorch&logoColor=e06c75)
![Model: 3D CNN](https://img.shields.io/badge/model-3D%20CNN-cba6f7?style=flat-square&labelColor=1e1e24)
![Veri: 3D MRI](https://img.shields.io/badge/veri-3D%20MRI-89b4fa?style=flat-square&labelColor=1e1e24)
![Durum: geliştiriliyor](https://img.shields.io/badge/durum-geli%C5%9Ftiriliyor-8fb573?style=flat-square&labelColor=1e1e24)

[Yaklaşım](#yaklaşım) · [Sonuçlar](#sonuçlar) · [Veri](#veri) · [Kurulum](#kurulum) · [Kullanım](#kullanım) · [Yol haritası](#yol-haritası)

</div>

> [!WARNING]
> Bu proje araştırma ve eğitim amaçlıdır. Tıbbi teşhis için kullanılamaz.

## Yaklaşım

Hipokampus, hafızayla ilgili küçük bir beyin bölgesidir ve Alzheimer'da erken küçülen yapılardan biridir. HAFIZA bu yüzden beynin tamamı yerine önce bu bölgeye bakar.

```mermaid
flowchart LR
    A["🧠 <b>MRI</b><br>571 tarama"] --> B["👥 <b>Eşleştirme</b><br>239 kişi"]
    B --> C["✂️ <b>Kesim</b><br>hipokampus kutusu"]
    C --> D["🔀 <b>Bölme</b><br>kişiye göre 5 kat"]
    D --> E["📏 <b>Karşılaştırma</b><br>basit model"]
    D --> F["🤖 <b>3D CNN</b><br>252 bin parametre"]
    classDef veri fill:#1e1e24,stroke:#89b4fa,stroke-width:2px,color:#e6e6ea
    classDef islem fill:#1e1e24,stroke:#cba6f7,stroke-width:2px,color:#e6e6ea
    classDef hazir fill:#1e1e24,stroke:#8fb573,stroke-width:2px,color:#e6e6ea
    class A,B veri
    class C,D islem
    class E,F hazir
```

| Özellik | Ne işe yarar |
| --- | --- |
| 🎯 **Hipokampus odaklı** | İki hipokampusu içeren 96×72×60 mm'lik kutu, tüm beynin yaklaşık 14'te biri |
| 🧊 **Gerçek 3D** | Tek tek kesitlere değil, hacmin kendisine bakar |
| 🪶 **Hafif model** | Az veriye uygun, 252 bin parametreli küçük ve modern bir CNN |
| 👥 **Kişiye göre bölme** | Aynı kişi hiçbir zaman hem eğitimde hem testte yer almaz |
| 🔍 **Tekrar eden kişiler** | İki veri setinde farklı kimlikle geçen 109 kişi görüntüden bulunup birleştirildi |

## Sonuçlar

Görev, sağlıklı (CN) ve Alzheimer (AD) taramalarını ayırmak. Değerler 5 katlı çapraz doğrulamanın ortalamasıdır.

| Model | Dengeli doğruluk | AUC | Durum |
| --- | :---: | :---: | :---: |
| Yaş, cinsiyet, kafa içi hacmi | %52,1 | 0,562 | ✅ |
| **Bunlar + kutudaki sıvı oranı** | **%69,4** | **0,761** | ✅ |
| 3D CNN | %69,9 | 0,791 | ✅ |

> [!NOTE]
> Rastgele tahmin %50 dengeli doğruluk ve 0,5 AUC verir. 3D CNN'in geçmesi gereken çıta kalın yazılan satırdır.
> İlk 3D CNN bu çıtayla aynı düzeydedir: 0,5 puanlık fark, katlar arasındaki yaklaşık 8 puanlık sapmanın çok altında kalır.

## Veri

[Radiata brain-structure](https://huggingface.co/datasets/radiata-ai/brain-structure) setinin OASIS-1 ve OASIS-2 kısmı, 60 yaş ve üstü kullanılır.

| | Kişi |
| --- | :---: |
| 🟣 Sadece Alzheimer (AD) | 116 |
| 🔵 Sadece sağlıklı (CN) | 109 |
| 🟡 İki etiketi de olan | 14 |
| **Toplam** | **239** |

Veriler bu depoda bulunmaz, `data/` klasörünün içeriği git'e eklenmez. Her veri seti kendi kullanım şartlarına tabidir.

## Kurulum

Python 3.12 veya üstü gerekir.

**1. Projeyi indir**

```sh
git clone https://github.com/nulyx/hafiza.git
cd hafiza
python -m venv .venv
```

**2. PyTorch'u kur**

| Bilgisayar | Komut |
| --- | --- |
| Ekran kartı yok | `.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| NVIDIA ekran kartı | `.venv/bin/pip install torch` |

**3. Kalanları kur**

```sh
.venv/bin/pip install -e ".[dev]"
```

## Kullanım

Komutlar proje klasöründe, bu sırayla çalıştırılır:

| Komut | Ne yapar |
| --- | --- |
| `.venv/bin/python -m hafiza.data.radiata` | 📥 Taramaları indirir (yaklaşık 1,2 GB) |
| `.venv/bin/python -m hafiza.data.prepare` | 🧹 Kişileri eşleştirir, kesimleri ve katları hazırlar |
| `.venv/bin/python -m hafiza.baseline.run` | 📏 Karşılaştırma modelini dener |
| `.venv/bin/python -m hafiza.training.run --seeds 3` | 🤖 3D CNN'i eğitir (NVIDIA ekran kartı önerilir) |

Eğitilmiş modeller [Releases](https://github.com/nulyx/hafiza/releases) sayfasındadır.

<details>
<summary><b>Google Colab'da eğitim</b></summary>

<br>

Ekran kartı yoksa eğitim, terminalden Colab T4 üzerinde yapılabilir. 15 model yaklaşık 75 dakika sürer.

```sh
.venv/bin/pip install -e ".[colab]"
.venv/bin/colab new -s hafiza --gpu T4
.venv/bin/python -m hafiza.remote.colab send
.venv/bin/python -m hafiza.remote.colab start --seeds 3
.venv/bin/python -m hafiza.remote.colab status
.venv/bin/python -m hafiza.remote.colab fetch
.venv/bin/colab stop -s hafiza
```

`send` veriyi 5 MB'lık parçalar halinde yükler ve doğrular. `fetch` sonuçları `data/runs/cnn` klasörüne indirir. Oturum açık kaldıkça Colab birimi harcanır, bu yüzden iş bitince kapatılmalıdır.

</details>

<details>
<summary><b>Geliştirme</b></summary>

<br>

| Komut | Ne yapar |
| --- | --- |
| `.venv/bin/ruff check .` | Kod hatalarını arar |
| `.venv/bin/ruff format .` | Kodu biçimlendirir |
| `.venv/bin/pytest` | Testleri çalıştırır |

Aynı kontroller `main` dalına her push'ta ve pull request'lerde GitHub Actions üzerinde de çalışır.

</details>

<details>
<summary><b>Klasörler</b></summary>

<br>

| Klasör | İçerik |
| --- | --- |
| `src/hafiza/data/` | İndirme, eşleştirme, kesim ve bölme |
| `src/hafiza/baseline/` | Karşılaştırma modeli |
| `src/hafiza/evaluation/` | Bütün modellerin ortak metrikleri |
| `src/hafiza/models/` | 3D CNN mimarisi |
| `src/hafiza/training/` | Eğitim döngüsü ve veri artırma |
| `src/hafiza/remote/` | Google Colab'da eğitim |
| `tests/` | Testler |
| `docs/` | Dokümanlar ve görseller |
| `data/` | Veriler, sadece yerelde |

</details>

## Yol haritası

- [x] Veriyi indirme ve temizleme
- [x] Hipokampus kesimi ve kişiye göre bölme
- [x] Karşılaştırma modeli
- [x] Hafif 3D CNN ile CN / AD ayrımı
- [ ] Karşılaştırma modelini açık farkla geçmek
- [ ] Tüm beyinle karşılaştırma
- [ ] Hafif bilişsel bozukluğu (MCI) da ekleyen üç sınıflı model

## Belgeler

| Dosya | İçerik |
| --- | --- |
| 🗺️ [PLAN.md](PLAN.md) | Planlanan özellikler |
| 📓 [DEVLOG.md](DEVLOG.md) | Eklenen özellikler |
| 🔬 [METHODS.md](METHODS.md) | Veri ve değerlendirme yöntemleri |
| 🤖 [AGENTS.md](AGENTS.md) | Proje kuralları |

## Lisans

Kodlar [MIT](LICENSE) lisanslıdır. Lisans veri setlerini kapsamaz, onlar kendi kullanım şartlarına tabidir.
