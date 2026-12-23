"""Yeniden tanıma ayarlarını TEK BİR VİDEOYA BAĞLI OLMADAN seçer ve başarısını ölçer.

Sorun: Biri önüne geçince arkadaki kişi bir an görünmez olur; tekrar görününce sistem onu
"eski kişi" olarak tanımalı (yoksa tekrar sayılır ya da geçişi kaçırılır).

Yöntem (yapay saklanma testi, elle etiket gerekmez):
  1. 1_videolar klasöründeki TÜM videolarda takipçinin kesintisiz izlediği kişiler toplanır.
  2. Her kişi, rastgele bir anda 0,2-2 saniye "saklanmış gibi" gizlenir.
  3. Kişi yeniden göründüğünde sistemin önüne aday olarak HEM o kişinin kendisi HEM DE o anda
     yakındaki başka insanlar konur (zor durum: kalabalıkta birden çok kişi kaybolmuş gibi).
       - Kendisini seçerse   -> DOĞRU
       - Başkasını seçerse   -> YANLIŞ EŞLEŞME (en kötü hata)
       - Kimseyi seçmezse    -> KAÇIRMA (yeni kişi sanılır)
  4. Ayrıca kişinin kendisi adaylardan çıkarılır: sistem bu durumda kimseyi seçmemeli.
     Birini seçerse -> YANLIŞ ALARM.
Saklanan kişinin kim olduğunu biz bildiğimiz için doğru cevap kesin olarak bellidir.

Çalıştırma:  python yeniden_tanima_testi.py   (ilk çalıştırmada 24 video işlenir, ~15 dakika sürer)
Çıktı:       ciktilar/yeniden_tanima_testi.txt
"""
import itertools
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import sayim
from sayim import KLASOR, VARSAYILAN_MODEL, VARSAYILAN_TAKIP, model_yukle

VIDEOLAR = KLASOR.parent / "1_videolar"
ONBELLEK = KLASOR / "ciktilar" / ".yeniden_tanima_verisi.pkl"
RAPOR = KLASOR / "ciktilar" / "yeniden_tanima_testi.txt"
SURE = 15          # her videonun ilk 15 saniyesi
ANALIZ_FPS = 10    # saniyede ~10 kare


def veri_topla():
    """Her videoda her kişinin her karedeki ayak noktası, boyu ve kıyafet renklerini kaydeder."""
    veri = pickle.loads(ONBELLEK.read_bytes()) if ONBELLEK.exists() else []
    bitmis = {d["video"] for d in veri}
    videolar = sorted(VIDEOLAR.glob("*.mp4"))
    for n, v in enumerate(videolar, 1):
        if v.stem in bitmis:
            continue
        t0 = time.time()
        H = 720
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        atla = max(1, round(fps / ANALIZ_FPS))
        model, _ = model_yukle(VARSAYILAN_MODEL, 960)   # her videoda yeni model = takipçi sıfırdan başlar
        kayit, k = [], 0
        while k < fps * SURE:
            if k % atla:
                if not cap.grab():
                    break
                k += 1
                continue
            ok, kare = cap.read()
            if not ok:
                break
            H = min(720, kare.shape[0])
            if kare.shape[0] > 720:
                kare = cv2.resize(kare, (int(kare.shape[1] * 720 / kare.shape[0]) // 2 * 2, 720))
            r = model.track(kare, persist=True, tracker=str(VARSAYILAN_TAKIP), imgsz=960, conf=0.1,
                            classes=[0], verbose=False)[0]
            if r.boxes is not None and r.boxes.id is not None:
                for (x1, y1, x2, y2), tid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
                    g = sayim.gorunum(kare, x1, y1, x2, y2, bacak=False)
                    b = sayim.gorunum(kare, x1, y1, x2, y2, bacak=True)
                    if g is None or b is None:
                        continue
                    # (kare, takip no, ayak x, ayak y, boy, gövde rengi, gövde+bacak rengi)
                    kayit.append((k, tid, (x1 + x2) / 2, y2, y2 - y1,
                                  g.astype(np.float16), b.astype(np.float16)))
            k += 1
        cap.release()
        veri.append({"video": v.stem, "fps": fps, "H": H, "kayit": kayit})
        ONBELLEK.write_bytes(pickle.dumps(veri))   # her videodan sonra kaydet (yarıda kalırsa devam eder)
        print(f"[{n}/{len(videolar)}] {v.stem}: {len(kayit)} kişi-kare, {time.time() - t0:.0f} sn", flush=True)
    return veri


def testleri_hazirla(veri, tohum=0):
    """Yapay saklanma durumlarını üretir. Her durum için aday çiftlerinin ölçümleri önceden hesaplanır."""
    rng = np.random.default_rng(tohum)
    durumlar = []   # her biri: {"gercek": ölçüm veya None, "diger": [ölçüm, ...]}
    for v in veri:
        fps, H = v["fps"], v["H"]
        izler = {}
        for k, tid, x, y, boy, g, b in v["kayit"]:
            izler.setdefault(tid, []).append((k, x, y, boy, g, b))
        # güvenilir izler: en az 2,5 sn, ani sıçrama yok (takipçinin kendi hatalarını teste katmamak için)
        guvenilir = {}
        for tid, iz in izler.items():
            if (iz[-1][0] - iz[0][0]) / fps < 2.5:
                continue
            adim = [np.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(iz, iz[1:])]
            if max(adim) < 0.08 * H:
                guvenilir[tid] = iz
        kare_dizin = {}     # kare numarası -> o karede görünen kişiler (yakındaki "rakip" adayları bulmak için)
        for tid, iz in izler.items():
            for i, s in enumerate(iz):
                kare_dizin.setdefault(s[0], []).append((tid, i))

        def durum_al(iz, i):
            """i. örnekte kaybolan kişinin bilinen son durumu: konum, hız, kıyafet renkleri."""
            on = iz[max(0, i - 5):i + 1]
            if len(on) >= 2:
                hiz = ((on[-1][1] - on[0][1]) / (on[-1][0] - on[0][0]), (on[-1][2] - on[0][2]) / (on[-1][0] - on[0][0]))
            else:
                hiz = (0.0, 0.0)
            g = np.mean([s[4].astype(np.float32) for s in on], axis=0)
            b = np.mean([s[5].astype(np.float32) for s in on], axis=0)
            return (iz[i][1], iz[i][2]), hiz, g, b

        # Her güvenilir kişiyi rastgele 3 farklı anda "sakla"
        for tid, iz in guvenilir.items():
            for _ in range(3):
                i = int(rng.integers(5, len(iz) - 3)) if len(iz) > 9 else None
                if i is None:
                    continue
                bosluk_sn = rng.uniform(0.2, 2.0)   # ne kadar süre görünmez kalacak
                hedef = iz[i][0] + bosluk_sn * fps
                j = next((j for j in range(i + 1, len(iz)) if iz[j][0] >= hedef), None)
                if j is None:
                    continue
                q = iz[j]           # kişinin yeniden göründüğü an
                bosluk = q[0] - iz[i][0]

                # Sistemin sayim.py'de yaptığı ölçümün aynısı: tahmin edilen konuma uzaklık + renk farkları
                def olc(son, hiz, g, b):
                    adim_ = min(bosluk, fps)
                    tahmin = (son[0] + hiz[0] * adim_, son[1] + hiz[1] * adim_)
                    d = np.hypot(q[1] - tahmin[0], q[2] - tahmin[1])
                    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
                    bh = lambda a, c: float(cv2.compareHist(f32(a), f32(c), cv2.HISTCMP_BHATTACHARYYA))
                    return (d, q[3], bosluk / fps, bh(q[4], g), bh(q[5], b), bh(q[5][128:] * 2, b[128:] * 2))

                gercek = olc(*durum_al(iz, i))
                diger = []
                for tid2, i2 in kare_dizin.get(iz[i][0], []):
                    if tid2 == tid or i2 < 1:
                        continue
                    iz2 = izler[tid2]
                    if np.hypot(iz2[i2][1] - q[1], iz2[i2][2] - q[2]) > 3 * q[3]:
                        continue    # çok uzaktaki insanlar zaten aday olamaz
                    diger.append(olc(*durum_al(iz2, i2)))
                durumlar.append({"gercek": gercek, "diger": diger, "video": v["video"]})
    return durumlar


def renk_farki(o, olcu):
    """olcu: 'gövde' | 'gövde+bacak' (tek histogram) | 'ikisi de' (gövde VE bacak ayrı ayrı benzemeli)."""
    if olcu == "gövde":
        return o[3]
    if olcu == "gövde+bacak":
        return o[4]
    return max(o[3], o[5])


def degerlendir(durumlar, r0, rk, esik, olcu, pay=0.0):
    """Bir ayar için: doğru / yanlış eşleşme / kaçırma / yanlış alarm oranları.
    pay > 0: en iyi iki aday birbirine bu kadar yakın puanlıysa karar verilmez (emin değilsen eşleştirme)."""

    def puan(o):
        """sayim.eslesme_puani ile aynı kural: çok uzak veya rengi çok farklıysa aday değil."""
        d, boy, sn = o[0], o[1], o[2]
        R = boy * (r0 + rk * sn)
        g = renk_farki(o, olcu)
        if d > R or g > esik:
            return None
        return d / R + g

    def sec(puanlar):
        """(seçilen indeks veya None) döndürür."""
        sirali = sorted((p, i) for i, p in enumerate(puanlar) if p is not None)
        if not sirali:
            return None
        if pay and len(sirali) > 1 and sirali[1][0] - sirali[0][0] < pay:
            return None
        return sirali[0][1]

    dogru = yanlis = kacir = alarm = 0
    for dr in durumlar:
        p_d = [puan(o) for o in dr["diger"]]
        secim = sec([puan(dr["gercek"])] + p_d)      # 0 = gerçek kişi
        if secim == 0:
            dogru += 1
        elif secim is not None:
            yanlis += 1
        else:
            kacir += 1
        if sec(p_d) is not None:                     # kişinin kendisi yokken birini seçerse
            alarm += 1
    n = len(durumlar)
    return dogru / n, yanlis / n, kacir / n, alarm / n


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    veri = veri_topla()
    durumlar = testleri_hazirla(veri)
    zor = sum(1 for d in durumlar if d["diger"])
    satirlar = [f"YAPAY SAKLANMA TESTİ: {len(veri)} video, {len(durumlar)} saklanma durumu "
                f"({zor} tanesinde yakında başka insanlar da var)\n"]
    sonuclar = []
    # Bütün ayar birleşimleri denenir: 3 × 3 × 7 × 3 × 3 = 567 ayar
    for r0, rk, esik, olcu, pay in itertools.product((0.3, 0.45, 0.6), (0.4, 0.6, 0.9),
                                                     (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6),
                                                     ("gövde", "gövde+bacak", "ikisi de"), (0.0, 0.1, 0.2)):
        d, y, k, a = degerlendir(durumlar, r0, rk, esik, olcu, pay)
        # Yanlış eşleşme ve yanlış alarm, kaçırmadan daha zararlı (yanlış kişiyi birleştirir) -> 2 kat ceza
        sonuclar.append((d - 2 * (y + a), r0, rk, esik, olcu, pay, d, y, k, a))
    sonuclar.sort(reverse=True)
    satirlar.append(f"{'yarıçap':>11s} {'renk eşiği':>10s} {'renk ölçüsü':>12s} {'pay':>4s} | {'DOĞRU':>6s} "
                    f"{'YANLIŞ':>7s} {'KAÇIRMA':>8s} {'Y.ALARM':>8s} | puan")
    for skor, r0, rk, esik, olcu, pay, d, y, k, a in sonuclar[:12]:
        satirlar.append(f"{r0:4.2f}+{rk:4.2f}·sn {esik:10.2f} {olcu:>12s} {pay:4.1f} | "
                        f"{d:6.1%} {y:7.1%} {k:8.1%} {a:8.1%} | {skor:.3f}")
    eski = next(s for s in sonuclar if s[1:6] == (0.45, 0.6, 0.45, "gövde", 0.0))
    satirlar.append(f"\nÖnceki ayar (metro videosuna göre seçilen): DOĞRU {eski[6]:.1%}, "
                    f"YANLIŞ {eski[7]:.1%}, KAÇIRMA {eski[8]:.1%}, Y.ALARM {eski[9]:.1%}")
    en = sonuclar[0]
    satirlar.append(f"SEÇİLEN AYAR: yarıçap {en[1]}+{en[2]}·sn, renk eşiği {en[3]}, renk ölçüsü '{en[4]}', "
                    f"belirsizlik payı {en[5]}")
    metin = "\n".join(satirlar)
    print(metin)
    RAPOR.write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
