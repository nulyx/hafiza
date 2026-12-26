# Ayrıntılı 3D görünüm

GitHub 3D sayfaları kendi içinde açamaz. Çevirip yakınlaştırmak için:

1. Aşağıdan sayfanın bağlantısına tıkla.
2. Sağ üstteki **indirme düğmesine** (Download raw file) bas.
3. İnen dosyayı tarayıcıda aç. İnternet bağlantısı gerekir.

Projeyi bilgisayarına indirdiysen `docs/views` klasöründeki `.html` dosyasına çift tıklaman yeterli.

İki pencere birbirinden bağımsız döner. Sürükleyince döner, fare tekerleğiyle yakınlaşır.

## Hipokampus modeli

**[hippocampus.html](hippocampus.html)**

![Hipokampus modeli](hippocampus.gif)

## Bütün beyin modeli

**[brain.html](brain.html)**

![Bütün beyin modeli](brain.gif)

## Nasıl hazırlandı

- **Beyin:** Gerçek bir kişi değil, herkese açık MNI152 şablonu. Copyright (C) 1993-2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
- **Isı haritası:** 444 kişinin haritalarının ortalaması. Her kişi, onu eğitimde görmemiş modelle açıklandı ve sonuca eşit katıldı.
- **Netlik:** Harita kabadır, hipokampusta yaklaşık 12 mm, bütün beyinde 24 mm.
- **Anlamı:** Modelin nereye baktığını gösterir, hastalığın orada olduğunu kanıtlamaz.

Yeniden üretmek için: `.venv/bin/python scripts/test/make_gifs.py`
