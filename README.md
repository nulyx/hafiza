<div align="center">

<img src="docs/banner.svg" alt="HAFIZA" width="100%">

**H**ipokampal **A**trofi **F**arkındalığı için **İ**leri **Z**ekâ **A**nalizi<br>
Beyin MRI taramalarına bakarak Alzheimer'ı tespit etmeyi amaçlayan derin öğrenme projesi.

**Türkçe** · [English](README.en.md)

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-e8b26a?style=flat-square&labelColor=1e1e24&logo=python&logoColor=e8b26a)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-e06c75?style=flat-square&labelColor=1e1e24&logo=pytorch&logoColor=e06c75)
![Model: 3D CNN](https://img.shields.io/badge/model-3D%20CNN-cba6f7?style=flat-square&labelColor=1e1e24)
![Veri: 3D MRI](https://img.shields.io/badge/veri-3D%20MRI-89b4fa?style=flat-square&labelColor=1e1e24)
![Durum: geliştiriliyor](https://img.shields.io/badge/durum-geli%C5%9Ftiriliyor-8fb573?style=flat-square&labelColor=1e1e24)

[Böyle çalışır](#böyle-çalışır) · [Yaklaşım](#yaklaşım) · [Sonuçlar](#sonuçlar) · [Veri](#veri) · [Kurulum](#kurulum) · [Kullanım](#kullanım) · [Yol haritası](#yol-haritası)

</div>

> [!WARNING]
> Bu proje araştırma ve eğitim amaçlıdır. Tıbbi teşhis için kullanılamaz.

## Böyle çalışır

**MRI taraması girer → model 3D olarak inceler → "sağlıklı" veya "Alzheimer" der.** Aşağıda solda modele verilen görüntü, sağda modelin karar verirken en çok kullandığı yerler dönüyor.

<table>
<tr>
<th align="center"><img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hipokampus modeli</th>
<th align="center"><img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Bütün beyin modeli</th>
</tr>
<tr>
<td><a href="docs/views/README.md#hipokampus-modeli"><img src="docs/views/hippocampus.gif" alt="Hipokampus modeli: solda girdi, sağda kararda kullandığı yerler" width="100%"></a></td>
<td><a href="docs/views/README.md#bütün-beyin-modeli"><img src="docs/views/brain.gif" alt="Bütün beyin modeli: solda girdi, sağda kararda kullandığı yerler" width="100%"></a></td>
</tr>
<tr>
<td align="center">Hafıza bölgesini inceler<br>Hastaların <b>%84</b>'ünü, sağlıklıların <b>%63</b>'ünü bildi</td>
<td align="center">Beynin tamamını inceler<br>Hastaların <b>%81</b>'ini, sağlıklıların <b>%50</b>'sini bildi</td>
</tr>
<tr>
<td align="center"><a href="docs/views/README.md#hipokampus-modeli"><img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> <b>3D olarak kendin çevir</b></a></td>
<td align="center"><a href="docs/views/README.md#bütün-beyin-modeli"><img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> <b>3D olarak kendin çevir</b></a></td>
</tr>
</table>

<sub>Sarı ve beyaz yerler kararı en çok etkiler. Beyin gerçek bir kişi değil, herkese açık MNI152 şablonudur. Harita 444 kişinin ortalamasıdır ve hastalığın orada olduğunu kanıtlamaz.</sub>

## Yaklaşım

Hipokampus, hafızayla ilgili küçük bir beyin bölgesidir ve Alzheimer'da erken küçülen yapılardan biridir. HAFIZA'nın ana modeli bu yüzden sadece bu bölgeye bakar. Bu seçimi sınamak için aynı mimariyle **bütün beyne bakan** ikinci bir model de eğitildi.

| | <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hipokampus modeli | <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Bütün beyin modeli |
| --- | :---: | :---: |
| Baktığı yer | İki hipokampus ve çevresi | Beynin tamamı |
| Çözünürlük | 1,5 mm | 3 mm |
| Parametre | ~519 bin | ~519 bin |
| Eğitim verisi ve katlar | Aynı | Aynı |

```mermaid
flowchart LR
    A["◈ <b>MRI</b><br>778 tarama"] --> B["◎ <b>Eşleştirme</b><br>444 kişi"]
    B --> C["▣ <b>Kesim</b><br>hipokampus kutusu"]
    B --> H["◇ <b>Küçültme</b><br>bütün beyin, 3 mm"]
    C --> D["◫ <b>Bölme</b><br>kişiye göre 5 kat"]
    H --> D
    D --> E["△ <b>Karşılaştırma</b><br>basit model"]
    D --> F["◈ <b>Hipokampus modeli</b><br>3D CNN"]
    D --> I["◇ <b>Bütün beyin modeli</b><br>3D CNN"]
    E --> G["⬡ <b>Dış test</b><br>başka bir hastane"]
    F --> G
    I --> G
    classDef veri fill:#1e1e24,stroke:#89b4fa,stroke-width:2px,color:#e6e6ea
    classDef islem fill:#1e1e24,stroke:#cba6f7,stroke-width:2px,color:#e6e6ea
    classDef hazir fill:#1e1e24,stroke:#8fb573,stroke-width:2px,color:#e6e6ea
    class A,B veri
    class C,D,H islem
    class E,F,G,I hazir
```

| Özellik | Ne işe yarar |
| --- | --- |
| <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> **Hipokampus odaklı** | İki hipokampusu içeren 96×72×60 mm'lik kutu, tüm beynin yaklaşık 14'te biri |
| <img src="docs/icons/volume3d.svg" width="16" height="16" alt="" align="top"> **Gerçek 3D** | Tek tek kesitlere değil, hacmin kendisine bakar |
| <img src="docs/icons/symmetry.svg" width="16" height="16" alt="" align="top"> **Sağ-sol karşılaştırma** | Aynı küçük ağ iki hipokampusu da okur, sonra ikisinin ortalamasına ve farkına bakar |
| <img src="docs/icons/lightweight.svg" width="16" height="16" alt="" align="top"> **Hafif model** | ConvNeXt V2 blokları, 3D konumsal kodlama ve birleşik dikkat (attention) katmanı, toplam ~519 bin parametre |
| <img src="docs/icons/people.svg" width="16" height="16" alt="" align="top"> **Kişiye göre bölme** | Aynı kişi hiçbir zaman hem eğitimde hem testte yer almaz |
| <img src="docs/icons/dedup.svg" width="16" height="16" alt="" align="top"> **Tekrar eden kişiler** | İki veri setinde farklı kimlikle geçen 109 kişi görüntüden bulunup birleştirildi |

## Sonuçlar

Görev, sağlıklı (CN) ve Alzheimer (AD) taramalarını ayırmak. Değerler 5 katlı çapraz doğrulamanın ortalamasıdır.

**Şimdiki veri (OASIS ve BrainLat, 444 kişi)**

| Model | Dengeli doğruluk | AUC | Bulunan hasta | Bulunan sağlıklı |
| --- | :---: | :---: | :---: | :---: |
| Yaş, cinsiyet, kafa içi hacmi | %58,6 | 0,610 | %60,5 | %56,7 |
| <img src="docs/icons/baseline.svg" width="16" height="16" alt="" align="top"> **Karşılaştırma modeli** (bunlar + kutudaki sıvı oranı) | **%70,3** | **0,778** | **%69,5** | **%71,1** |
| <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hipokampus modeli (3D CNN) | %73,4 | 0,820 | %84,2 | %62,7 |
| <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Bütün beyin modeli (3D CNN) | %65,6 | 0,743 | %81,3 | %49,9 |

En iyi sonucu hipokampus modeli verdi, ama karşılaştırma modeliyle arasındaki fark henüz kesin değil: AUC farkının %95 aralığı -0,002 ile 0,085. En zayıf yanı, sağlıklıların yaklaşık %37'sine hasta demesi.

Bütün beyin modeli hipokampus modelinin gerisinde kaldı ve çıtayı geçemedi. Doğrulama hatası da 5 katın hepsinde daha yüksek (ortalama 0,626'ya karşı 0,521). Bu, beynin geri kalanının bilgi taşımadığını kanıtlamaz: bütün beyin yarı çözünürlükte verildi ve az kişiyle geniş bir alandan öğrenmek daha zordur.

**Veri setine göre AUC**

| Model | OASIS | BrainLat | Dış test (İspanya, 52 kişi) |
| --- | :---: | :---: | :---: |
| <img src="docs/icons/baseline.svg" width="16" height="16" alt="" align="top"> Karşılaştırma modeli | 0,765 | 0,803 | 0,795 |
| <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hipokampus modeli | 0,774 | 0,857 | 0,871 |
| <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Bütün beyin modeli | 0,669 | 0,777 | 0,844 |

Dış testte sadece 17 sağlıklı kişi var, bu yüzden oradaki sonuçlar belirsizdir. Orada üç model de hastaların %97'sini buldu, ama iki 3D CNN sağlıklıların sadece %41'ini, karşılaştırma modeli %12'sini tanıdı.

**Modeller nereye bakıyor**

- **Hipokampus modeli** en çok iki yandaki hipokampus bölgelerine bakıyor. Haritanın en güçlü noktası sol hipokampusun bulunduğu yerde.
- **Bütün beyin modeli** hipokampusa değil, beynin ortasındaki sıvı boşluklarının (ventriküller) çevresine odaklanıyor. Bu boşluklar beyin küçüldükçe genişler, ama bu yaşlanmayla da olur.

**İlk sürüm (sadece OASIS, 239 kişi)**

| Model | Dengeli doğruluk | AUC | Durum |
| --- | :---: | :---: | :---: |
| Yaş, cinsiyet, kafa içi hacmi | %52,1 | 0,562 | <img src="docs/icons/check.svg" width="16" height="16" alt="Tamamlandı" align="top"> |
| Bunlar + kutudaki sıvı oranı | %69,4 | 0,761 | <img src="docs/icons/check.svg" width="16" height="16" alt="Tamamlandı" align="top"> |
| İlk 3D CNN ([v0.1.0](https://github.com/nulyx/hafiza/releases/tag/v0.1.0)) | %69,9 | 0,791 | <img src="docs/icons/check.svg" width="16" height="16" alt="Tamamlandı" align="top"> |

> [!NOTE]
> Rastgele tahmin %50 dengeli doğruluk ve 0,5 AUC verir. 3D CNN'in geçmesi gereken çıta kalın yazılan satırdır.
> İlk 3D CNN kendi verisindeki çıtayla aynı düzeydedir: 0,5 puanlık fark, katlar arasındaki yaklaşık 8 puanlık sapmanın çok altında kalır.
> İlk sürüm farklı kişilerle ölçüldüğü için şimdiki veriyle karşılaştırılmaz.

## Veri

Üç açık veri setinin 60 yaş ve üstü taramaları kullanılır. Hiçbiri başvuru veya üyelik istemez.

| Veri seti | AD | CN | Boyut | Kullanım | Lisans |
| --- | :---: | :---: | :---: | --- | --- |
| [Radiata](https://huggingface.co/datasets/radiata-ai/brain-structure) (OASIS-1 ve OASIS-2, ABD) | 130 | 123 | 1,2 GB | Eğitim ve test | Sayfasındaki şartlar |
| [BrainLat](https://doi.org/10.7303/syn51549340) (Latin Amerika), [FOMO260K](https://huggingface.co/datasets/FOMO-MRI/FOMO260K) içindeki kopyası | 107 | 98 | 3,6 GB | Eğitim ve test | CC0 |
| [Zenodo 3935636](https://zenodo.org/records/3935636) (İspanya) | 35 | 17 | 0,5 GB | Sadece dış test | CC BY 4.0 |

Sayılar kişi sayısıdır. OASIS'te 14 kişinin zamanla etiketi değiştiği için bu kişiler iki sütunda da sayılır, toplam 239 kişidir. BrainLat'ta yalnızca hem hasta hem sağlıklı kişilerin çekildiği cihazlar kullanılır, nedeni [METHODS.md](METHODS.md) dosyasındadır.

Ön eğitim için ayrıca iki açık, CC0 lisanslı sağlıklı yaşlanma veri seti kullanılır ([Precision Aging Network](https://openneuro.org/datasets/ds007522) — 796 kişi ve [Dallas Lifespan](https://openneuro.org/datasets/ds004856) — 298 kişi; 60+ yaş). Bu veriler `data/pretrain/` klasöründe ayrı tutulur ve hiçbir zaman AD/CN eğitimine "sağlıklı" olarak karıştırılmaz.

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
.venv/bin/pip install -e ".[dev,colab]"
```

**4. Google hesabına bağlan** (bir kez)

```sh
.venv/bin/colab sessions
```

## Kullanım

Komutlar proje klasöründe, bu sırayla çalıştırılır:

| Komut | Ne yapar |
| --- | --- |
| `.venv/bin/python scripts/data/prepare_data.py` | <img src="docs/icons/download.svg" width="16" height="16" alt="" align="top"> Veriyi Colab'da indirip işler, sonucu bilgisayara indirir. Veri zaten varsa önce sorar |
| `.venv/bin/python scripts/data/prepare_pretrain.py` | <img src="docs/icons/download.svg" width="16" height="16" alt="" align="top"> Sağlıklı yaş ön eğitim verisini (Precision Aging + Dallas Lifespan) Colab'da hazırlar |
| `.venv/bin/python scripts/train/train_baseline.py` | <img src="docs/icons/baseline.svg" width="16" height="16" alt="" align="top"> Karşılaştırma modelini bu bilgisayarda eğitir ve ölçer |
| `.venv/bin/python scripts/train/pretrain_hippocampus.py` | <img src="docs/icons/pretrain.svg" width="16" height="16" alt="" align="top"> Hipokampus modelini sağlıklı beyinlerde yaş tahminiyle Colab'da ön eğitir |
| `.venv/bin/python scripts/train/pretrain_brain.py` | <img src="docs/icons/pretrain.svg" width="16" height="16" alt="" align="top"> Bütün beyin modelini sağlıklı beyinlerde yaş tahminiyle Colab'da ön eğitir |
| `.venv/bin/python scripts/train/train_hippocampus.py` | <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hipokampusa bakan modeli Colab'da eğitir (`--pretrained auto` ile ön eğitimden başlar) |
| `.venv/bin/python scripts/train/train_brain.py` | <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Bütün beyne bakan modeli Colab'da eğitir (`--pretrained auto` ile ön eğitimden başlar) |
| `.venv/bin/python scripts/train/train_stack_hippocampus.py` | <img src="docs/icons/stack.svg" width="16" height="16" alt="" align="top"> Hipokampus MRI skorunu yaş, cinsiyet ve kafa hacmiyle bu bilgisayarda birleştirir |
| `.venv/bin/python scripts/train/train_stack_brain.py` | <img src="docs/icons/stack.svg" width="16" height="16" alt="" align="top"> Bütün beyin MRI skorunu yaş, cinsiyet ve kafa hacmiyle bu bilgisayarda birleştirir |
| `.venv/bin/python scripts/test/test_baseline.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Karşılaştırma modelini bu bilgisayarda test eder |
| `.venv/bin/python scripts/test/test_hippocampus.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Hipokampus modelini Colab'da test eder |
| `.venv/bin/python scripts/test/test_brain.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Bütün beyin modelini Colab'da test eder |
| `.venv/bin/python scripts/test/test_stack_hippocampus.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Birleştirilmiş hipokampus modelini bu bilgisayarda test eder |
| `.venv/bin/python scripts/test/test_stack_brain.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Birleştirilmiş bütün beyin modelini bu bilgisayarda test eder |
| `.venv/bin/python scripts/test/test_all.py` | <img src="docs/icons/benchmark.svg" width="16" height="16" alt="" align="top"> Eğitilmiş bütün modelleri Colab'da test eder, sonuçları tek tabloda gösterir |
| `.venv/bin/python scripts/test/view_hippocampus.py` | <img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> Hipokampus modelinin kararını tarayıcıda 3D gösterir |
| `.venv/bin/python scripts/test/view_brain.py` | <img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> Bütün beyin modelinin kararını tarayıcıda 3D gösterir |
| `.venv/bin/python scripts/test/make_gifs.py` | <img src="docs/icons/spin.svg" width="16" height="16" alt="" align="top"> README'deki dönen görselleri yeniden üretir (haritalar Colab'da hesaplanır) |

Colab'da çalışan komutlar ilerlemeyi yüzde olarak gösterir. Yarıda kesilirse aynı komut kaldığı yerden devam eder.

İlk sürümün modelleri [Releases](https://github.com/nulyx/hafiza/releases) sayfasındadır. Mimari değiştiği için onlar sadece `v0.1.0` etiketindeki kodla çalışır.

<details>
<summary><b>Veri hazırlığında neler olur</b></summary>

<br>

Hepsi Colab'da, T4 ekran kartlı bir makinede yapılır:

1. Büyük arşivlerin içinden sadece gereken dosyalar indirilir (toplam 5,3 GB, hepsi Colab'da kalır).
2. Ham taramalarda beyin kafatasından ayrılır, parlaklık düzeltilir ve beyin standart konuma getirilir.
3. Hizalaması bozuk çıkan taramalar elenir ve ekrana yazılır.
4. Aynı kişinin farklı kimlikleri birleştirilir, hipokampus kutusu kesilir ve kişiler 5 kata bölünür.

İşlenmiş veri 5 MB'lık parçalar halinde `data/processed` klasörüne iner ve Colab kapanır.

</details>

<details>
<summary><b>Colab komutları nasıl çalışır</b></summary>

<br>

Her komut T4 ekran kartlı bir oturum açar, işi orada yapar, sonucu indirir ve oturumu kapatır. Eğitim komutu önce işlenmiş veriyi 5 MB'lık parçalar halinde yükler, sonra 5 model eğitir. Sonuçlar `data/runs/<model>/<tarih>` klasörüne iner ve karşılaştırma tablosu ekrana yazılır.

| Durum | Ne olur |
| --- | --- |
| Ctrl+C veya internet kesintisi | İş Colab'da sürer, aynı komut yeniden bağlanır |
| Program hata verirse | Hata ekrana yazılır, oturum kapanır |
| Sonuç indirilemezse | Oturum açık kalır, aynı komut tekrar dener |
| Vazgeçmek | Aynı komutun sonuna `--stop` eklenir |

Oturum açık kaldıkça Colab birimi harcanır. Eğitim için yüklenen tabloda yaş ve cinsiyet bulunmaz. `test_all.py` bunları da yükler, çünkü karşılaştırma modeli onlarla çalışır.

Test komutları her modelin en yeni eğitimini kullanır ve her kişiyi, onu eğitimde görmemiş modelle test eder. `test_all.py` eğitilmemiş modelleri atlar. Veri eğitimden sonra değiştiyse test başlamaz. Colab'da yapılan testlerin sonucu `data/runs/test` klasörüne de kaydedilir.

</details>

<details>
<summary><b>3D görüntüleyici</b></summary>

<br>

İki pencere birbirinden bağımsız döner: solda modele giren kısım, sağda karara en çok etki eden yerlerin ısı haritası. Üstte modelin cevabı ve gerçek etiket yazar. Her kişi için onu eğitimde hiç görmemiş model kullanılır.

| Seçenek | Ne yapar |
| --- | --- |
| `--label AD` | Rastgele bir hasta seçer (`CN` sağlıklı) |
| `--scan 12` | Belirli bir taramayı açar |
| `--external` | Dış test hastanesinden seçer |

Sayfalar `data/views/hippocampus` ve `data/views/brain` klasörlerine kaydedilir. Harita kabadır (hipokampusta yaklaşık 12 mm, bütün beyinde 24 mm). Modelin nereye baktığını gösterir, hastalığın orada olduğunu kanıtlamaz.

</details>

<details>
<summary><b>Geliştirme</b></summary>

<br>

| Komut | Ne yapar |
| --- | --- |
| `.venv/bin/ruff check .` | Kod hatalarını arar |
| `.venv/bin/ruff format .` | Kodu biçimlendirir |
| `.venv/bin/pytest -m "not model"` | Hafif testleri çalıştırır |
| `.venv/bin/pytest` | Model çalıştıranlar dahil bütün testleri çalıştırır |

Aynı kontroller `main` dalına her push'ta ve pull request'lerde GitHub Actions üzerinde de çalışır.

</details>

<details>
<summary><b>Klasörler</b></summary>

<br>

| Klasör | İçerik |
| --- | --- |
| `scripts/data/` | Veri hazırlama komutları |
| `scripts/train/` | Ön eğitim, eğitim ve birleştirme komutları |
| `scripts/test/` | Test ve 3D görüntüleme komutları |
| `src/hafiza/data/` | Eşleştirme, kesim, bölme ve ön eğitim verisi |
| `src/hafiza/data/sources/` | Veri setlerini indirme |
| `src/hafiza/data/process/` | Ham taramaları standart hale getirme |
| `src/hafiza/baseline/` | Karşılaştırma modeli |
| `src/hafiza/stacking/` | MRI logit'i ile tablo verilerini birleştiren model (Seçenek B) |
| `src/hafiza/evaluation/` | Bütün modellerin ortak metrikleri |
| `src/hafiza/models/` | 3D CNN mimarisi |
| `src/hafiza/training/` | Ön eğitim, eğitim döngüsü, kalibrasyon ve veri artırma |
| `src/hafiza/explain/` | Kararın 3D ısı haritası ve GIF çizimi |
| `src/hafiza/remote/` | Google Colab'da hazırlık, ön eğitim ve eğitim |
| `tests/` | Testler |
| `docs/` | Dokümanlar, özel simgeler ve görseller |
| `data/` | Veriler, sadece yerelde |

</details>

## Yol haritası

- [x] Veriyi indirme ve temizleme
- [x] Hipokampus kesimi ve kişiye göre bölme
- [x] Karşılaştırma modeli
- [x] Hafif 3D CNN ile CN / AD ayrımı
- [x] Daha fazla açık veri ve başka hastaneden dış test
- [x] Tüm beyinle karşılaştırma
- [x] Sağlıklı beyinlerde yaş tahmini ön eğitimi ve özellik bazlı birleştirme (kod)
- [ ] Karşılaştırma modelini açık farkla geçmek
- [ ] Hafif bilişsel bozukluğu (MCI) da ekleyen üç sınıflı model

## Belgeler

| Dosya | İçerik |
| --- | --- |
| <img src="docs/icons/plan.svg" width="16" height="16" alt="" align="top"> [PLAN.md](PLAN.md) | Planlanan özellikler |
| <img src="docs/icons/log.svg" width="16" height="16" alt="" align="top"> [DEVLOG.md](DEVLOG.md) | Eklenen özellikler |
| <img src="docs/icons/methods.svg" width="16" height="16" alt="" align="top"> [METHODS.md](METHODS.md) | Veri ve değerlendirme yöntemleri |
| <img src="docs/icons/rules.svg" width="16" height="16" alt="" align="top"> [AGENTS.md](AGENTS.md) | Proje kuralları |

## Lisans

Kodlar [MIT](LICENSE) lisanslıdır. Lisans veri setlerini kapsamaz, onlar kendi kullanım şartlarına tabidir.

Görsellerdeki şablon beyin: MNI152, Copyright (C) 1993-2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
