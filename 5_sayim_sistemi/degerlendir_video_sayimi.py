"""Gerçek sistemin (tespit + takip) videodaki ANLIK KİŞİ SAYISI doğruluğunu ölçer.

Etiketli resimler videolardan 0,5 saniyede bir alındı: "<video>_00012..." = videonun 6. saniyesi.
Sistem videoyu baştan sona işler; etiketli her anda sistemin gördüğü kişi sayısı, etiketteki
kişi sayısıyla karşılaştırılır.

  doğrulama (valid) videoları -> ayar seçmek için
  test videoları              -> sonucu raporlamak için (ayar seçerken HİÇ kullanılmaz)

Çalıştırma:  python degerlendir_video_sayimi.py --set test
             python degerlendir_video_sayimi.py --set valid --takip baska_ayar.yaml
"""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
from sayim import KLASOR, VARSAYILAN_TAKIP, videoyu_isle

PROJE = KLASOR.parent


def etiket_sayilari(set_adi):
    """{video: {saniye: kişi sayısı}}"""
    sonuc = {}
    for e in (PROJE / "2_veri_seti" / set_adi / "labels").glob("*.txt"):
        m = re.match(r"(.+?)_(\d{5})_", e.name)
        if not m:
            continue
        video, sira = m.group(1), int(m.group(2))
        n = sum(1 for satir in e.read_text().splitlines() if satir.strip())
        sonuc.setdefault(video, {})[sira * 0.5] = n
    return sonuc


def olc(set_adi, takip=VARSAYILAN_TAKIP, atla=2, cikti=None, yaz=True, imgsz=960):
    """Bir bölümdeki (valid / test) bütün videoları gerçek sistemle işler ve anlık kişi sayısını
    etiketlerle karşılaştırır. Döner: (genel doğruluk, rapor satırları)"""
    cikti = Path(cikti or KLASOR / "ciktilar" / "video_sayimi")
    etiket = etiket_sayilari(set_adi)
    toplam_hata = toplam_gercek = toplam_yon = toplam_an = 0
    satirlar = []
    for video, anlar in sorted(etiket.items()):
        yol = PROJE / "1_videolar" / f"{video}.mp4"
        # Arayüzle aynı işlem: tespit + takip + yeniden tanıma (çizgi burada önemsiz, sadece kişi sayısına bakılıyor)
        r = videoyu_isle(yol, (0.5, 0.0, 0.5, 1.0), ("Giriş", "Çıkış"), cikti=cikti, takip=takip, atla=atla, imgsz=imgsz,
                         ilerleme=lambda o, y: None)
        cap = cv2.VideoCapture(str(yol))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()
        # izler.csv'de her satır = bir karede görülen bir kişi -> kare başına satır sayısı = o karede görülen kişi
        kare_sayim = Counter(int(k[0]) for k in csv.reader(open(r["izler"], encoding="utf-8"), delimiter=";")
                             if k[0].isdigit())
        islenen = sorted(kare_sayim) or [0]
        hata = gercek = yon = 0
        for sn, n in anlar.items():
            hedef = round(sn * fps)               # etiketli resmin videodaki kare numarası
            en_yakin = min(islenen, key=lambda k: abs(k - hedef))   # işlenen en yakın kare (en fazla 1 kare uzak)
            if abs(en_yakin - hedef) > atla:
                en_yakin = None
            tahmin = kare_sayim.get(en_yakin, 0) if en_yakin is not None else 0
            hata += abs(tahmin - n)
            yon += tahmin - n                     # eğilim: + ise fazla, - ise eksik sayıyor
            gercek += n
        toplam_hata += hata
        toplam_gercek += gercek
        toplam_yon += yon
        toplam_an += len(anlar)
        satirlar.append(f"{video:18s} {len(anlar):4d} an  ortalama hata {hata / len(anlar):5.2f} kişi  "
                        f"doğruluk %{100 * (1 - hata / gercek):5.1f}  eğilim {yon / len(anlar):+5.2f}  "
                        f"(farklı kişi: {r['kisi_sayisi']})")
    dogruluk = 1 - toplam_hata / toplam_gercek
    satirlar.append(f"GENEL ({set_adi}): anlık kişi sayısı doğruluğu %{100 * dogruluk:.1f}, "
                    f"eğilim {toplam_yon / toplam_an:+.2f} kişi (eksi = eksik sayıyor)")
    if yaz:
        print("\n".join(satirlar), flush=True)
    return dogruluk, satirlar


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="test", choices=["train", "valid", "test"])
    p.add_argument("--takip", default=str(VARSAYILAN_TAKIP))
    a = p.parse_args()
    _, s = olc(a.set, a.takip)
    (KLASOR / "ciktilar" / f"video_sayimi_{a.set}.txt").write_text("\n".join(s) + "\n", encoding="utf-8")
