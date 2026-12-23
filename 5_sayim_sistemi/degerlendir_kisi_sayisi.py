"""Anlık kişi sayısının doğruluğunu ölçer.

Test setindeki her görüntüde modelin bulduğu kişi sayısını, etiketlerdeki
gerçek kişi sayısıyla karşılaştırır. Ayrıca yoğunluk seviyesinin
(düşük / orta / yüksek) doğru tahmin edilip edilmediğine bakar.

Kullanım:  python degerlendir_kisi_sayisi.py
Çıktı:     ciktilar/kisi_sayisi_degerlendirme.csv  ve ekrana özet
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

KLASOR = Path(__file__).resolve().parent
# Komut satırı ayarları: hangi veri, hangi model, yoğunluk eşikleri, en düşük güven, görüntü boyutu
p = argparse.ArgumentParser()
p.add_argument("--veri", default=str(KLASOR.parent / "2_veri_seti/test"))
p.add_argument("--model", default=str(KLASOR.parent / "4_model/best.pt"))
p.add_argument("--esik", type=int, nargs=2, default=[10, 20])
p.add_argument("--conf", type=float, default=0.3)
p.add_argument("--imgsz", type=int, default=960)
args = p.parse_args()


def seviye(n):
    """Kişi sayısını yoğunluk seviyesine çevirir (sayim.py'deki yogunluk() ile aynı kural)."""
    return "DÜŞÜK" if n < args.esik[0] else ("ORTA" if n < args.esik[1] else "YÜKSEK")


veri = Path(args.veri)
model = YOLO(args.model)
satirlar = []
# Her test görüntüsü: etiket dosyasındaki satır sayısı = gerçek kişi sayısı, modelin kutu sayısı = tahmin
for img in sorted((veri / "images").glob("*.jpg")):
    etiket = veri / "labels" / f"{img.stem}.txt"
    gercek = sum(1 for s in etiket.read_text().splitlines() if s.strip())
    tahmin = len(model.predict(str(img), imgsz=args.imgsz, conf=args.conf, classes=[0], verbose=False)[0].boxes)
    video = img.name.split("_jpg.rf.")[0].rsplit("_", 1)[0]   # "bugis_metro_00012_jpg.rf..." -> "bugis_metro"
    satirlar.append([video, img.name.split("_jpg.rf.")[0], gercek, tahmin, tahmin - gercek,
                     seviye(gercek), seviye(tahmin)])

cikti = KLASOR / "ciktilar"
cikti.mkdir(exist_ok=True)
with open(cikti / "kisi_sayisi_degerlendirme.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["video", "goruntu", "gercek_kisi", "tahmin_kisi", "fark", "gercek_yogunluk", "tahmin_yogunluk"])
    w.writerows(satirlar)


def ozet(ad, rows):
    """Bir grup görüntü için ortalama hata, sayım doğruluğu ve yoğunluk seviyesi doğruluğunu yazar."""
    g = sum(r[2] for r in rows)
    mae = sum(abs(r[4]) for r in rows) / len(rows)
    dogruluk = 1 - sum(abs(r[4]) for r in rows) / g
    seviye_dogru = sum(r[5] == r[6] for r in rows) / len(rows)
    print(f"{ad:18s} {len(rows):4d} görüntü | ort. gerçek {g / len(rows):5.1f} kişi | "
          f"ort. mutlak hata {mae:4.2f} kişi | sayım doğruluğu %{100 * dogruluk:5.1f} | "
          f"yoğunluk seviyesi doğru %{100 * seviye_dogru:5.1f}")


gruplar = defaultdict(list)   # sonuçları videoya göre grupla (her test videosu ayrı satır)
for r in satirlar:
    gruplar[r[0]].append(r)
print("\n=== ANLIK KİŞİ SAYISI DEĞERLENDİRMESİ (test seti) ===")
for ad, rows in sorted(gruplar.items()):
    ozet(ad, rows)
ozet("TOPLAM", satirlar)
print("\nSayım doğruluğu = 1 - (toplam mutlak hata / toplam gerçek kişi)")
