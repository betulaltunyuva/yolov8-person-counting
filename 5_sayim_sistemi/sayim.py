"""Akıllı İnsan Sayım ve Yoğunluk Analiz Sistemi

Eğitilmiş YOLOv8 modeli (best.pt) ile videodaki insanları bulur, ByteTrack ile
takip eder, sanal bir çizgiden geçenleri yönüne göre sayar (giriş / çıkış),
anlık kişi sayısını ve yoğunluğu (düşük / orta / yüksek) videonun üstüne yazar.

Kullanım (komut satırı):
    python sayim.py ../1_videolar/bugis_metro.mp4
    python sayim.py ../1_videolar/yaz_yaya_gecidi.mp4 --esik 10 20
Arayüz ile kullanım:  python arayuz.py

Çıktılar (ciktilar/ klasörüne):
    <video>_sonuc.mp4   işlenmiş video
    <video>_zaman.csv   her saniye: anlık kişi, yoğunluk, toplam giriş / çıkış
    <video>_ozet.txt    son sayılar
    <video>_izler.csv   her kişinin her karedeki ayak noktası
    <video>_gecisler.csv     her sayım anı: saniye, yön, kişi numarası
    <video>_isi_haritasi.jpg insanların en çok bulunduğu yerler (kırmızı = çok)

GENEL AKIŞ (her kare için):
    1) Model (YOLOv8) karedeki insanları kutu olarak bulur.
    2) Takipçi (ByteTrack) aynı kişiye kareler boyunca aynı numarayı vermeye çalışır.
    3) Numara değişirse "yeniden tanıma" katmanımız kişiyi konum + kıyafet rengiyle eski kaydına bağlar.
    4) Kişinin ayak noktası sarı çizginin bir yanından öbür yanına geçince yönüne göre 1 kez sayılır.
    5) Anlık kişi sayısından yoğunluk (DÜŞÜK / ORTA / YÜKSEK) bulunur ve kareye yazılır.
"""
import argparse  # 	Terminalden parametre alır
import csv       # Analiz sonuçlarını kaydeder
import statistics  # Medyan hesaplar    
from collections import deque  # Son kişi sayılarını saklar
from pathlib import Path  # Dosya yollarını yönetir

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont  # 	Videonun üzerine Türkçe yazılar yazar
from ultralytics import YOLO

KLASOR = Path(__file__).resolve().parent
VARSAYILAN_MODEL = KLASOR.parent / "4_model/best.pt"
VARSAYILAN_TAKIP = KLASOR / "takip_ayari.yaml"

# Sadece komut satırı kullanımı içindir; arayüz çizgiyi kendisi otomatik bulur (arayuz.py -> otomatik_cizgi).
# Her video için sayım çizgisi. Koordinatlar 0-1 arası (genişlik, yükseklik oranı).
# "yonler": (1. yön adı, 2. yön adı). 1. yön = çizginin "+" tarafından "-" tarafına geçiş.
# Yatay çizgi (1,y)->(0,y): 1. yön = yukarıdan aşağı. Dikey çizgi (x,0)->(x,1): 1. yön = soldan sağa.
AYARLAR = {
    # Yaya geçidi: insanlar soldan sağa / sağdan sola yürüyor -> dikey çizgi
    "yaz_yaya_gecidi": {"cizgi": (0.5, 0.45, 0.5, 1.0), "yonler": ("Soldan sağa", "Sağdan sola")},
    # Metro çıkışı: insanlar kapıdan kameraya doğru geliyor -> yatay çizgi
    "bugis_metro": {"cizgi": (1.0, 0.78, 0.0, 0.78), "yonler": ("Giriş", "Çıkış")},
}
VARSAYILAN_AYAR = {"cizgi": (1.0, 0.7, 0.0, 0.7), "yonler": ("Giriş", "Çıkış")}

YESIL, TURUNCU, KIRMIZI = (40, 180, 60), (255, 150, 0), (220, 40, 40)  # RGB: yoğunluk rozeti renkleri

# Kaybolan kişiyi yeniden tanıma ayarları. Tek bir videoya göre DEĞİL, 24 videoda 2141 "yapay saklanma"
# testiyle seçildi (yeniden_tanima_testi.py): yanlış kişiyle eşleştirme %2,3'te tutulurken en çok doğru eşleşme.
ALGORITMA_SURUMU = 4          # sayım yöntemi değişince artar (arayüzdeki eski kayıtlı sonuçlar yenilenir)
ESLESME_YARICAP = (0.3, 0.4)   # arama yarıçapı = boy × (0,3 + 0,4 × kayıp saniye)
ESLESME_RENK = 0.35            # en fazla renk farkı (0 = aynı, 1 = tamamen farklı)
ESLESME_PAY = 0.2              # en iyi iki aday bundan yakın puanlıysa emin değiliz: eşleştirme yapma
GORUNUM_BACAK = True           # kıyafet rengi: gövde + bacak bölgesi

_OV_HAZIR = None   # OpenVINO hazırlığı bir kere yapılır; sonucu burada saklanır ("GPU", "CPU" veya "")


def _openvino_hazirla():
    """OpenVINO varsa modeli Intel ekran kartında (GPU) çalıştırır; yoksa işlemcide.
    Aynı model, aynı ağırlıklar: sadece hesaplama ekran kartına taşınır (bu bilgisayarda ~6 kat hızlı)."""
    global _OV_HAZIR
    if _OV_HAZIR is not None:
        return _OV_HAZIR
    try:
        import openvino as ov
        cihaz = "GPU" if "GPU" in ov.Core().available_devices else None
        if cihaz:
            orijinal = ov.Core.compile_model
            onbellek = str(KLASOR / "ciktilar" / ".ov_onbellek")

            # Kütüphane modeli derlerken bu fonksiyon çağrılır: cihazı ekran kartı (GPU) yaparız.
            # CACHE_DIR: derlenmiş model diske kaydedilir, sonraki açılışlarda saniyeler içinde yüklenir.
            def gpu_ile(self, model, device_name=None, config=None, **kw):
                try:
                    return orijinal(self, model, "GPU", {"CACHE_DIR": onbellek})
                except Exception:                 # ekran kartında sorun çıkarsa işlemciyle devam et
                    return orijinal(self, model, device_name or "CPU", config or {})
            ov.Core.compile_model = gpu_ile
        _OV_HAZIR = cihaz or "CPU"
    except ImportError:
        _OV_HAZIR = ""
    return _OV_HAZIR


# Yatay (16:9) videolar için modelin yatay biçimli hâli: kare biçimde karenin ~%44'ü boş dolgu olurdu.
YATAY_BOY = {960: 576, 640: 384}


def model_yukle(model_yolu=VARSAYILAN_MODEL, imgsz=960, yatay=False):
    """Eğitilmiş modeli yükler. best.pt'nin OpenVINO'ya çevrilmiş hâli varsa onu kullanır:
    yatay=True ise 4_model/best_960x544_openvino_model (yatay video), değilse best_960_openvino_model (kare).
    Döner: (model, cihaz_adı). Modele verilecek boyut için: model_boyutu()"""
    model_yolu = Path(model_yolu)
    ov_klasor = model_yolu.parent / f"{model_yolu.stem}_{imgsz}_openvino_model"
    yatay_klasor = model_yolu.parent / f"{model_yolu.stem}_{imgsz}x{YATAY_BOY.get(imgsz, 0)}_openvino_model"
    if yatay and yatay_klasor.exists():
        ov_klasor = yatay_klasor
    if ov_klasor.exists() and _openvino_hazirla() == "GPU":  # ekran kartı yoksa PyTorch daha hızlı
        return YOLO(str(ov_klasor), task="detect"), f"OpenVINO ({_OV_HAZIR})"
    return YOLO(str(model_yolu)), "PyTorch (CPU)"


def model_boyutu(model, imgsz):
    """Modele verilecek görüntü boyutu: yatay model için [yükseklik, genişlik], kare model için tek sayı."""
    klasor = str(getattr(model, "model_name", ""))
    if f"{imgsz}x{YATAY_BOY.get(imgsz, 0)}" in klasor:
        return [YATAY_BOY[imgsz], imgsz]
    return imgsz


def font_bul(boyut):
    """Türkçe karakterleri (ğ, ş, ı...) gösterebilen kalın bir yazı tipi bulur."""
    for yol in ["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if Path(yol).exists():
            return ImageFont.truetype(yol, boyut)
    return ImageFont.load_default()


def uzaklik(nokta, a, b):
    """Noktanın çizgiye işaretli uzaklığı (piksel). İşaret (+/-) hangi tarafta olduğunu gösterir."""
    d = (b[0] - a[0]) * (nokta[1] - a[1]) - (b[1] - a[1]) * (nokta[0] - a[0])
    return d / np.hypot(b[0] - a[0], b[1] - a[1])


def cizgi_hizasinda(nokta, a, b):
    """Nokta, çizginin başı ile sonu arasındaki bölgede mi?"""
    ab = np.subtract(b, a)
    t = np.dot(np.subtract(nokta, a), ab) / np.dot(ab, ab)
    return 0.0 <= t <= 1.0


def _renk_hist(bolge):
    """Bir resim bölgesinin renk dağılımı (16 renk tonu × 8 doygunluk = 128 kutucuk).
    HSV kullanılır: ışık değişse de renk tonu (kırmızı, mavi...) pek değişmez."""
    if bolge.size < 30:                   # bölge çok küçükse (uzaktaki kişi) güvenilmez
        return None
    hsv = cv2.cvtColor(bolge, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)


def gorunum(kare, x1, y1, x2, y2, bacak=None):
    """Kişinin kıyafet renkleri: gövde (ve istenirse bacak) bölgesinin renk histogramı.
    Kaybolan kişiyi yeniden tanımak için kullanılır."""
    bacak = GORUNUM_BACAK if bacak is None else bacak
    h, w = y2 - y1, x2 - x1
    # Kutunun kenarları (%20) alınmaz: oralarda arka plan ya da yandaki kişi olabilir.
    # Gövde = kutunun %15-%55 yüksekliği (baş hariç), bacak = %55-%90 (ayakkabı ve zemin hariç).
    xa, xb = max(0, int(x1 + 0.2 * w)), int(x2 - 0.2 * w)
    govde = _renk_hist(kare[max(0, int(y1 + 0.15 * h)):int(y1 + 0.55 * h), xa:xb])
    if not bacak:
        return govde
    alt = _renk_hist(kare[max(0, int(y1 + 0.55 * h)):int(y1 + 0.9 * h), xa:xb])
    if govde is None or alt is None:
        return None
    return np.vstack([govde, alt]) / 2


def gorunum_farki(h1, h2):
    """0 = aynı renkler, 1 = tamamen farklı."""
    if h1 is None or h2 is None or h1.shape != h2.shape:
        return 0.5
    # Bhattacharyya uzaklığı: iki renk dağılımının ne kadar örtüştüğünü ölçer.
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


def eslesme_puani(ham, boy, hist, son, hiz, eski_hist, bosluk, fps):
    """Yeni görünen kişi (ham, boy, hist) ile 'bosluk' kare önce kaybolan kişi aynı mı?
    Aynı olabilirse (puan, tahmin) döner (puan küçük = daha benzer), olamazsa None."""
    adim_ = min(bosluk, fps)
    tahmin = (son[0] + hiz[0] * adim_, son[1] + hiz[1] * adim_)   # yürümeye devam etseydi nerede olurdu
    d = np.hypot(ham[0] - tahmin[0], ham[1] - tahmin[1])
    R = boy * (ESLESME_YARICAP[0] + ESLESME_YARICAP[1] * bosluk / fps)  # uzun kayıp = geniş arama
    if d > R:
        return None
    g = gorunum_farki(hist, eski_hist)
    if g > ESLESME_RENK:
        return None                               # kıyafet rengi çok farklı: başka biri
    return d / R + g, tahmin                       # konum farkı + renk farkı: küçük olan kazanır


def yogunluk(sayi, esik):
    """Anlık kişi sayısını seviyeye çevirir. esik=(10, 20): 10'dan az DÜŞÜK, 20'den az ORTA, üstü YÜKSEK."""
    if sayi < esik[0]:
        return "DÜŞÜK", YESIL
    if sayi < esik[1]:
        return "ORTA", TURUNCU
    return "YÜKSEK", KIRMIZI


class VideoYazici:
    """İşlenmiş kareleri doğrudan H.264 videoya yazar (ffmpeg ayrı işlemde, model çalışırken paralel kodlar).
    Büyük videolar en fazla 720p'ye küçültülür: hem hızlı hem de her oynatıcıda açılır."""

    def __init__(self, yol, fps, W, H, en_fazla=720):
        o = min(1.0, en_fazla / H)
        self.boyut = (int(W * o) // 2 * 2, int(H * o) // 2 * 2)   # H.264 için en ve boy çift sayı olmalı
        self.yol, self.ffmpeg, self.cv = Path(yol), None, None
        try:
            import subprocess
            import imageio_ffmpeg
            self.ffmpeg = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{self.boyut[0]}x{self.boyut[1]}", "-r", f"{fps}", "-i", "-",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.yol)], stdin=subprocess.PIPE)
        except ImportError:                       # ffmpeg yoksa OpenCV ile yaz, sonra H.264'e çevir
            self.cv = cv2.VideoWriter(str(self.yol), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.boyut)

    def write(self, kare):
        if kare.shape[1::-1] != self.boyut:
            kare = cv2.resize(kare, self.boyut, interpolation=cv2.INTER_LINEAR)
        if self.ffmpeg:
            self.ffmpeg.stdin.write(np.ascontiguousarray(kare).tobytes())
        else:
            self.cv.write(kare)

    def release(self):
        if self.ffmpeg:
            self.ffmpeg.stdin.close()
            self.ffmpeg.wait()
        else:
            self.cv.release()
            h264_yap(self.yol)


class KareOkuyucu:
    """Video karelerini AYRI bir iş parçacığında okur ve 720p'ye küçültür.
    Model bir kareyi işlerken sonraki kareler hazırlanır (okuma + küçültme modeli bekletmez).
    Atlanan kareler çözülmeden geçilir. Kullanım: for kare_no, kare in KareOkuyucu(...): ..."""

    def __init__(self, cap, atla, boyut):
        import queue
        import threading
        self.cap, self.atla, self.boyut = cap, atla, boyut
        self.kuyruk = queue.Queue(maxsize=6)   # en fazla 6 kare önden hazırlanır (bellek dolmasın)
        self.dur = threading.Event()
        self.okunan = 0                         # videodan okunan toplam kare (atlananlar dahil)
        threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        k = 0
        while not self.dur.is_set():
            if k % self.atla:                   # atlanan kare: çözmeden geç
                if not self.cap.grab():
                    break
                k += 1
                continue
            ok, kare = self.cap.read()
            if not ok:
                break
            if kare.shape[1::-1] != self.boyut:
                kare = cv2.resize(kare, self.boyut, interpolation=cv2.INTER_LINEAR)
            self.kuyruk.put((k, kare))
            k += 1
        self.okunan = k
        self.kuyruk.put(None)                   # video bitti işareti

    def __iter__(self):
        while (oge := self.kuyruk.get()) is not None:
            yield oge

    def durdur(self):
        self.dur.set()


def h264_yap(yol):
    """Videoyu her oynatıcıda (Windows, PowerPoint, tarayıcı) açılan H.264 biçimine çevirir."""
    try:
        import subprocess
        import imageio_ffmpeg
    except ImportError:
        print("\n(Not: 'pip install imageio-ffmpeg' kurulursa video her oynatıcıda açılır biçime çevrilir.)")
        return
    gecici = yol.with_name(yol.stem + "_h264.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(yol),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(gecici)], check=True)
    gecici.replace(yol)


def videoyu_isle(video, cizgi, yonler, esik=(10, 20), cikti=KLASOR / "ciktilar",
                 model_yolu=VARSAYILAN_MODEL, takip=VARSAYILAN_TAKIP, conf=0.1, imgsz=960,
                 ilerleme=None, goster=False, numara=True, canli=None, atla=1, eslestir=True):
    """Bir videoyu işler. ilerleme(oran, yazi) verilirse ilerleme bilgisi gönderilir.

    Döner: {"video": işlenmiş video yolu, "zaman": csv, "ozet": txt, "izler": csv,
            "sayac": {yön: sayı}, "kayitlar": [[saniye, anlık, yoğunluk, yön1, yön2], ...],
            "ozet_metin": str}
    """
    video, cikti = Path(video), Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Büyük videolar baştan 720p'ye küçültülür. Model zaten kareyi 960 piksele indirerek baktığı için
    # tespit kalitesi değişmez; çizim, kayıt ve diğer her şey çok hızlanır.
    o = min(1.0, 720 / H0)
    W, H = int(W0 * o) // 2 * 2, int(H0 * o) // 2 * 2
    toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    x1, y1, x2, y2 = cizgi
    A, B = (x1 * W, y1 * H), (x2 * W, y2 * H)   # çizginin iki ucu (0-1 oranından piksele)
    yon1, yon2 = yonler

    sonuc_video = cikti / f"{video.stem}_sonuc.mp4"
    # atla=2: her 2. kare işlenir (30 fps video -> saniyede 15 kare). Takip için yeterli, ~2 kat hızlı.
    atla = max(1, int(atla))
    yazici = VideoYazici(sonuc_video, fps / atla, W, H)
    # her videoda yeni model = takipçi sıfırdan başlar. Yatay video (16:9) -> yatay biçimli model (dolgu yok)
    model, cihaz = model_yukle(model_yolu, imgsz, yatay=W / H >= 1.7)
    boyut = model_boyutu(model, imgsz)
    isi = np.zeros((H // 8 + 1, W // 8 + 1), np.float32)  # yoğunluk ısı haritası (ayak noktaları)
    ilk_kare = None
    font_b, font_k = font_bul(int(H * 0.032)), font_bul(int(H * 0.024))

    # Takipçi (ByteTrack) her kişiye bir numara (tid) verir. Kişi birinin arkasında kalınca bu numara
    # değişebilir. Bu yüzden kendi "kişi kaydımızı" tutarız: kaybolan kişi kısa süre içinde yakında ve
    # benzer kıyafet rengiyle yeniden görünürse ESKİ kaydına bağlanır -> aynı numara, tekrar sayılmaz.
    kisiler = []         # her gerçek kişi için kayıt: no, ilk taraf, sayıldı mı, son nokta, hız, görünüm
    numara_kisi = {}     # takipçi numarası -> kişi kaydı
    birlestirme = 0      # numarası değişip eski kaydına bağlanan kişi sayısı
    gecisler = []        # her sayım anı: saniye, yön, kişi no, x, y
    MAX_KAYIP = int(2.0 * fps)   # 2 saniyeye kadar kaybolan kişi yeniden tanınabilir
    sayac = {yon1: 0, yon2: 0}
    son_sayilar = deque(maxlen=max(1, int(fps / atla)))  # anlık sayıyı 1 saniyelik pencerede yumuşat
    kayitlar, kare_no, iz_kayit, son_saniye, islenen = [], 0, [], -1, 0
    PAY = 0.015 * H      # çizgiye bu kadar yakınken karar verilmez (titremeyle yanlış sayımı önler)
    SICRAMA = 0.08 * H   # kare başına bundan fazla zıplayan kişi = numara karışması, yeni kişi say

    okuyucu = KareOkuyucu(cap, atla, (W, H))   # kareler arka planda okunup küçültülür
    for kare_no, kare in okuyucu:
        islenen += 1
        if ilk_kare is None:
            ilk_kare = kare.copy()
        # Tespit + takip tek satırda: persist=True -> takipçi önceki kareleri hatırlar,
        # classes=[0] -> sadece "person" sınıfı, conf=0.1 -> zayıf kutular da takipçiye verilir
        # (takipçi bunları sadece var olan kişileri sürdürmek için kullanır; yeni kişi eşiği takip_ayari.yaml'da).
        r = model.track(kare, persist=True, tracker=str(takip), imgsz=boyut,
                        conf=conf, classes=[0], verbose=False)[0]
        kutular = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.empty((0, 4))
        idler = (r.boxes.id.int().cpu().tolist() if r.boxes is not None and r.boxes.id is not None
                 else [None] * len(kutular))

        aktif = {t for t in idler if t is not None}   # bu karede görünen takipçi numaraları

        def kayip_kisiyi_bul(ham, boy, hist):
            """Bu yeni numara, az önce kaybolan birinin devamı mı? En uygun eski kaydı döndürür."""
            en_iyi, en_iyi_puan, ikinci_puan = None, 9.0, 9.0
            for P in reversed(kisiler[-300:]):
                bosluk = kare_no - P["kare"]
                if bosluk <= 0 or bosluk > MAX_KAYIP:
                    continue
                if P["tid"] in aktif and numara_kisi.get(P["tid"]) is P:
                    continue                      # o kişi şu an zaten görünüyor
                if P["sayildi"] and uzaklik(ham, A, B) * uzaklik(P["son"], A, B) < 0:
                    continue                      # sayılmış kişi çizginin öbür yanına geri dönmez: başka biri
                sonuc_ = eslesme_puani(ham, boy, hist, P["son"], P["hiz"], P["hist"], bosluk, fps)
                if sonuc_ is None:
                    continue
                puan = sonuc_[0]
                if puan < en_iyi_puan:
                    en_iyi, en_iyi_puan, ikinci_puan = P, puan, en_iyi_puan
                elif puan < ikinci_puan:
                    ikinci_puan = puan
            if ikinci_puan - en_iyi_puan < ESLESME_PAY:
                return None                       # iki aday da benziyor: emin değiliz, yeni kişi say
            return en_iyi

        for (bx1, by1, bx2, by2), tid in zip(kutular, idler):
            ham = ((bx1 + bx2) / 2, by2)  # kişinin ayak noktası (kutunun alt ortası)
            renk = (200, 200, 200)
            P = None
            if tid is not None:
                P = numara_kisi.get(tid)
                if P is not None and (np.hypot(ham[0] - P["son"][0], ham[1] - P["son"][1])
                                      / max(1, kare_no - P["kare"])) > SICRAMA:
                    del numara_kisi[tid]          # numara başka birine geçmiş: eski kişiyi bırak
                    P = None
                if P is None:                     # bu numarayı ilk kez görüyoruz
                    hist = gorunum(kare, bx1, by1, bx2, by2)
                    P = kayip_kisiyi_bul(ham, by2 - by1, hist) if eslestir else None
                    if P is not None:             # kaybolan biri bulundu: eski kaydını sürdür
                        birlestirme += 1
                        numara_kisi.pop(P["tid"], None)
                    else:                         # gerçekten yeni biri: yeni kayıt aç
                        P = {"no": len(kisiler) + 1, "ilk": 0, "sayildi": False, "son": ham, "hiz": (0.0, 0.0),
                             "kare": kare_no, "hist": hist, "tid": tid}
                        kisiler.append(P)
                    P["tid"] = tid
                    numara_kisi[tid] = P
                elif islenen % 5 == 0:            # görünümü ara ara tazele
                    hist = gorunum(kare, bx1, by1, bx2, by2)
                    if hist is not None:
                        P["hist"] = hist if P["hist"] is None else cv2.addWeighted(P["hist"], 0.7, hist, 0.3, 0)
                # ayak noktasını yumuşat (kutu titremesini azaltır)
                bosluk = max(1, kare_no - P["kare"])
                ayak = (0.6 * P["son"][0] + 0.4 * ham[0], 0.6 * P["son"][1] + 0.4 * ham[1]) if bosluk <= atla \
                    else ham                      # uzun kayıptan sonra yumuşatma yapma
                # hız (kare başına piksel): kişi kaybolursa nereye gideceğini tahmin etmek için
                hiz = ((ayak[0] - P["son"][0]) / bosluk, (ayak[1] - P["son"][1]) / bosluk)
                P["hiz"] = (0.7 * P["hiz"][0] + 0.3 * hiz[0], 0.7 * P["hiz"][1] + 0.3 * hiz[1])
                P["son"], P["kare"] = ayak, kare_no
                iz_kayit.append([kare_no, P["no"], round(float(ayak[0])), round(float(ayak[1]))])
                isi[min(int(ayak[1]) // 8, isi.shape[0] - 1), min(int(ayak[0]) // 8, isi.shape[1] - 1)] += 1
                # SAYIM: kişinin çizginin hangi yanında başladığını hatırla ("ilk").
                # Öbür yana geçtiği an yönüne göre 1 kez say. Bir kez sayılan kişi bir daha sayılmaz.
                u = uzaklik(ayak, A, B)
                if abs(u) >= PAY:
                    t = 1 if u > 0 else -1
                    if P["ilk"] == 0:
                        P["ilk"] = t
                    elif not P["sayildi"] and t != P["ilk"] and cizgi_hizasinda(ayak, A, B):
                        yon = yon1 if P["ilk"] > 0 else yon2
                        sayac[yon] += 1
                        P["sayildi"] = True
                        gecisler.append([round(kare_no / fps, 1), yon, P["no"], round(float(ayak[0])), round(float(ayak[1]))])
                renk = (60, 200, 60) if P["sayildi"] else (235, 140, 30)  # BGR: yeşil = sayıldı
                if numara:                        # kişi numarası (numara değişse de aynı kalır)
                    yazi = str(P["no"])
                    (tw, th), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(kare, (int(bx1), int(by1) - th - 6), (int(bx1) + tw + 6, int(by1)), renk, -1)
                    cv2.putText(kare, yazi, (int(bx1) + 3, int(by1) - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(kare, (int(ayak[0]), int(ayak[1])), 5, renk, -1, cv2.LINE_AA)
            cv2.rectangle(kare, (int(bx1), int(by1)), (int(bx2), int(by2)), renk, 2, cv2.LINE_AA)

        cv2.line(kare, tuple(map(int, A)), tuple(map(int, B)), (0, 230, 255), 3, cv2.LINE_AA)

        # Anlık kişi = son 1 saniyedeki kutu sayılarının ortancası (tek karedeki hatalar ekrana yansımaz)
        son_sayilar.append(len(kutular))
        anlik = int(round(statistics.median(son_sayilar)))
        seviye, seviye_renk = yogunluk(anlik, esik)

        # Bilgi paneli (Türkçe karakterler için PIL ile yazılıyor)
        bolge = kare[:int(H * 0.32), :int(W * 0.45)]  # sadece panelin olduğu köşe (tüm kare yavaş)
        img = Image.fromarray(cv2.cvtColor(bolge, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")
        satir = int(H * 0.045)
        yx, yy = 28, 22
        etiket_x = yx + int(d.textlength("Yoğunluk: ", font=font_b))
        tw = int(d.textlength(seviye, font=font_b))
        pw = max(etiket_x + tw + 14, yx + int(d.textlength(f"Anlık kişi: {anlik}", font=font_b)),
                 yx + int(d.textlength(f"{yon1}: {sayac[yon1]}", font=font_b)),
                 yx + int(d.textlength(f"{yon2}: {sayac[yon2]}", font=font_b))) + 6
        d.rounded_rectangle([12, 12, pw, yy + 4 * satir + int(H * 0.035)], radius=10, fill=(0, 0, 0, 150))
        d.text((yx, yy), f"Anlık kişi: {anlik}", font=font_b, fill="white")
        d.text((yx, yy + satir), f"{yon1}: {sayac[yon1]}", font=font_b, fill=(120, 220, 255))
        d.text((yx, yy + 2 * satir), f"{yon2}: {sayac[yon2]}", font=font_b, fill=(255, 200, 120))
        d.text((yx, yy + 3 * satir), "Yoğunluk:", font=font_b, fill="white")
        d.rounded_rectangle([etiket_x - 6, yy + 3 * satir - 3, etiket_x + tw + 6, yy + 3 * satir + int(H * 0.038)],
                            radius=6, fill=seviye_renk)
        d.text((etiket_x, yy + 3 * satir), seviye, font=font_b, fill="white")
        d.text((yx, yy + 4 * satir), f"Süre: {kare_no / fps:5.1f} sn", font=font_k, fill=(210, 210, 210))
        kare[:bolge.shape[0], :bolge.shape[1]] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        yazici.write(kare)
        # Arayüzdeki canlı önizleme için her 2. kareyi gönder
        if canli and islenen % 2 == 0:
            canli(kare, kare_no / max(toplam_kare, 1), anlik, seviye, dict(sayac))
        if int(kare_no / fps) != son_saniye:      # her yeni saniyede bir satır kaydet (grafik için)
            son_saniye = int(kare_no / fps)
            kayitlar.append([round(kare_no / fps), anlik, seviye, sayac[yon1], sayac[yon2]])
            durum = f"{kare_no}/{toplam_kare} kare  anlık={anlik}  {yon1}={sayac[yon1]}  {yon2}={sayac[yon2]}"
            if ilerleme:
                ilerleme(min(kare_no / toplam_kare, 1.0), durum)
            else:
                print("\r" + durum, end="", flush=True)
        if goster:
            cv2.imshow("Sayim", cv2.resize(kare, (W // 2, H // 2)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                okuyucu.durdur()
                break

    kare_no = okuyucu.okunan or kare_no + 1      # videonun toplam kare sayısı (süre hesabı için)
    cap.release()
    yazici.release()
    cv2.destroyAllWindows() if goster else None
    if ilerleme:
        ilerleme(1.0, "Video kaydediliyor...")

    zaman = cikti / f"{video.stem}_zaman.csv"
    with open(zaman, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["saniye", "anlik_kisi", "yogunluk", yon1, yon2])
        w.writerows(kayitlar)
    izler = cikti / f"{video.stem}_izler.csv"
    with open(izler, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["kare", "id", "ayak_x", "ayak_y"])
        w.writerows(iz_kayit)
    anliklar = [k[1] for k in kayitlar] or [0]
    ozet_metin = (f"Video: {video.name}\nSüre: {kare_no / fps:.1f} sn\n"
                  f"{yon1}: {sayac[yon1]}\n{yon2}: {sayac[yon2]}\n"
                  f"Toplam geçiş: {sayac[yon1] + sayac[yon2]}\n"
                  f"Anlık kişi (ortalama / en fazla): {statistics.mean(anliklar):.1f} / {max(anliklar)}\n"
                  f"Takip edilen farklı kişi: {len(kisiler)}\n"
                  f"Numarası değişip yeniden tanınan: {birlestirme}\n"
                  f"Model: {cihaz}\n")
    gecis_yolu = cikti / f"{video.stem}_gecisler.csv"
    with open(gecis_yolu, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["saniye", "yon", "kisi_no", "x", "y"])
        w.writerows(gecisler)
    # Isı haritası: tüm ayak noktaları yumuşatılıp renklendirilir ve videonun ilk karesinin üstüne konur.
    isi_yolu = cikti / f"{video.stem}_isi_haritasi.jpg"
    if ilk_kare is not None:
        harita = cv2.GaussianBlur(isi, (0, 0), 6)
        harita = cv2.resize(harita / (harita.max() or 1), (W, H))
        renkli = cv2.applyColorMap((harita * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alfa = (np.clip(harita * 1.8, 0, 1) * 0.65)[..., None]
        cv2.imwrite(str(isi_yolu), (ilk_kare * (1 - alfa) + renkli * alfa).astype(np.uint8))
    ozet = cikti / f"{video.stem}_ozet.txt"
    ozet.write_text(ozet_metin, encoding="utf-8")
    return {"video": sonuc_video, "zaman": zaman, "ozet": ozet, "izler": izler, "sayac": sayac,
            "kayitlar": kayitlar, "ozet_metin": ozet_metin, "sure": kare_no / fps,
            "isi": isi_yolu, "cihaz": cihaz, "kisi_sayisi": len(kisiler), "birlestirme": birlestirme,
            "gecisler": gecis_yolu}


def main():
    """Komut satırından tek bir videoyu işler (arayüz olmadan)."""
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--model", default=str(VARSAYILAN_MODEL))
    p.add_argument("--cikti", default=str(KLASOR / "ciktilar"))
    p.add_argument("--esik", type=int, nargs=2, default=[10, 20],
                   help="yoğunluk eşikleri: <1. değer DÜŞÜK, <2. değer ORTA, üstü YÜKSEK")
    p.add_argument("--conf", type=float, default=0.1,
                   help="takibe verilen en düşük güven; yeni kişi eşiği takip_ayari.yaml içinde")
    p.add_argument("--takip", default=str(VARSAYILAN_TAKIP))
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--goster", action="store_true", help="işlenirken pencerede göster")
    args = p.parse_args()

    ayar = AYARLAR.get(Path(args.video).stem, VARSAYILAN_AYAR)
    sonuc = videoyu_isle(args.video, ayar["cizgi"], ayar["yonler"], args.esik, args.cikti,
                         args.model, args.takip, args.conf, args.imgsz, goster=args.goster)
    print("\n\n" + sonuc["ozet_metin"])


if __name__ == "__main__":
    main()
