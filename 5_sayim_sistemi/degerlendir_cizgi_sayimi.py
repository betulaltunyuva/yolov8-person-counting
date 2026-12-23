"""Çizgi sayımının (sağa / sola geçen) doğruluğunu ölçer.

1) elle_sayim/ klasöründeki videoyu izle (hazırlamak için: python elle_sayim_hazirla.py).
   Ayakları sarı çizginin bir yanından öbür yanına geçen kişileri, yönüne göre elle say.
2) Sayılarını elle_sayim.csv dosyasına yaz (Excel ile açabilirsin).
3) Bu kodu çalıştır:  python degerlendir_cizgi_sayimi.py

Sistemin saydığı değerler arayüzün kaydettiği sonuçlardan okunur: ciktilar/arayuz/<kimlik>/sonuc.json
(Bu yüzden videonun önce arayüzde bir kez analiz edilmiş olması gerekir.)
"""
import csv
import json
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
elle = KLASOR / "elle_sayim.csv"

sistem = {}  # video adı -> {yön: sayı}
for j in (KLASOR / "ciktilar" / "arayuz").glob("*/sonuc.json"):
    v = json.loads(j.read_text(encoding="utf-8"))
    sistem[Path(v["video"]).stem.replace("_sonuc", "")] = v["sayac"]   # örn. {"Giriş →": 2, "Çıkış ←": 23}

# Elle sayım dosyasından sadece sayı yazılmış satırları al
with open(elle, encoding="utf-8-sig") as f:
    satirlar = [r for r in csv.DictReader(f, delimiter=";") if r["elle_sayim"].strip()]
if not satirlar:
    raise SystemExit("elle_sayim.csv içinde henüz sayı yok. Elle saydığın değerleri yazıp tekrar çalıştır.")

toplam_gercek = toplam_hata = 0
print(f"\n{'video':18s} {'yön':12s} {'elle':>5s} {'sistem':>7s} {'fark':>5s} {'doğruluk':>9s}")
for r in satirlar:
    if r["video"] not in sistem:
        print(f"{r['video']}: arayüzde analiz edilmiş sonucu yok, önce arayüzde analiz et.")
        continue
    s = int(sistem[r["video"]][r["yon"]])
    gercek = int(r["elle_sayim"])
    fark = s - gercek
    # doğruluk = 1 - |sistem - elle| / elle   (örn. elle 24, sistem 23 -> %95,8)
    dogru = max(0.0, 1 - abs(fark) / gercek) if gercek else float(fark == 0)
    toplam_gercek += gercek
    toplam_hata += abs(fark)
    print(f"{r['video']:18s} {r['yon']:12s} {gercek:5d} {s:7d} {fark:+5d} {100 * dogru:8.1f}%")
if toplam_gercek:
    print(f"\nGENEL ÇİZGİ SAYIMI DOĞRULUĞU: %{100 * max(0, 1 - toplam_hata / toplam_gercek):.1f}  "
          f"(toplam mutlak hata {toplam_hata} / toplam gerçek geçiş {toplam_gercek})")
