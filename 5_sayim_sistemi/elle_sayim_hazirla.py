"""Elle sayım için video hazırlar.

Arayüzün kullandığı sayım çizgisini (sarı) ve yön oklarını orijinal videonun üstüne çizer.
Kutu YOKTUR: böylece sistemin ne saydığını görmeden, sadece insanlara bakarak sayarsın.
Altta büyük bir süre sayacı vardır (durdurup geri sarmak kolay olsun diye).

Çalıştırma:  python elle_sayim_hazirla.py
Çıktı:       elle_sayim/<video>_elle_sayim_icin.mp4
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from sayim import KLASOR, VideoYazici, font_bul

VIDEOLAR = KLASOR.parent / "1_videolar"
ARAYUZ = KLASOR / "ciktilar" / "arayuz"
HEDEF = KLASOR / "elle_sayim"


def yazi_bandi(kare, y1, y2, yazilar, font):
    """Karenin y1-y2 arasındaki şeridine Türkçe yazı yazar (sadece şerit PIL'e çevrilir, hızlı)."""
    serit = kare[y1:y2]
    img = Image.fromarray(cv2.cvtColor(serit, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    for (x, y), metin, renk in yazilar:
        g = d.textlength(metin, font=font)
        d.rounded_rectangle([x - 10, y - 6, x + g + 10, y + font.size + 10], radius=10, fill=(0, 0, 0, 175))
        d.text((x, y), metin, font=font, fill=renk)
    kare[y1:y2] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def hazirla(sonuc_json):
    """Arayüzün kaydettiği sonuçtan çizgi tipini ve yön adlarını okur, aynı çizgiyi orijinal videoya çizer."""
    v = json.loads(sonuc_json.read_text(encoding="utf-8"))
    ad = Path(v["video"]).stem.replace("_sonuc", "")
    kaynak = VIDEOLAR / f"{ad}.mp4"
    if not kaynak.exists():
        return
    ad1, ad2 = v["yonler"]
    dikey = v["tip"] == "dikey"
    cap = cv2.VideoCapture(str(kaynak))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W0, H0 = int(cap.get(3)), int(cap.get(4))
    o = min(1.0, 720 / H0)                # sistemle aynı: 720p'ye küçült
    W, H = int(W0 * o) // 2 * 2, int(H0 * o) // 2 * 2
    HEDEF.mkdir(exist_ok=True)
    cikti = HEDEF / f"{ad}_elle_sayim_icin.mp4"
    yaz = VideoYazici(cikti, fps, W, H)
    font = font_bul(int(H * 0.045))
    n = 0
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        kare = cv2.resize(kare, (W, H))
        if dikey:   # çizgi ekranın ortasında, dikey; 1. yön soldan sağa
            x = W // 2
            cv2.line(kare, (x, 0), (x, H), (0, 230, 255), 4, cv2.LINE_AA)
            cv2.arrowedLine(kare, (x - 90, int(H * 0.2)), (x + 90, int(H * 0.2)), (40, 200, 255), 5, cv2.LINE_AA, tipLength=.3)
            cv2.arrowedLine(kare, (x + 90, int(H * 0.28)), (x - 90, int(H * 0.28)), (255, 170, 70), 5, cv2.LINE_AA, tipLength=.3)
            ust = [((x + 110, 8), f"{ad1}", (255, 210, 60)), ((max(10, x - 110 - int(W * 0.2)), 8), f"{ad2}", (90, 180, 255))]
        else:       # çizgi yatay; 1. yön yukarıdan aşağı
            y = int(H * v.get("konum", 78) / 100)
            cv2.line(kare, (0, y), (W, y), (0, 230, 255), 4, cv2.LINE_AA)
            ust = [((20, 8), f"{ad1}     {ad2}", (255, 210, 60))]
        # Üstte yön adları, altta büyük süre sayacı (geçişi gördüğün saniyeyi not etmek için)
        yazi_bandi(kare, 0, int(H * 0.12), ust, font)
        yazi_bandi(kare, int(H * 0.86), H, [((20, int(H * 0.03)), f"Süre: {n / fps:5.1f} sn", (255, 255, 255))], font)
        yaz.write(kare)
        n += 1
    cap.release()
    yaz.release()
    print("hazır:", cikti)


if __name__ == "__main__":
    # Arayüzde analiz edilmiş her video için bir elle sayım videosu hazırla
    for j in sorted(ARAYUZ.glob("*/sonuc.json")):
        hazirla(j)
