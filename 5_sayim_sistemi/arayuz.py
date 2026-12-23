"""Akıllı İnsan Sayım - Web arayüzü

Çalıştırma:  ARAYUZU_AC.bat dosyasına çift tıkla  (veya: python arayuz.py)
Tarayıcıda açılır (açılmazsa: http://127.0.0.1:7860).

Sekmeler:
  🎥 Video Analizi   video yükle -> Analiz Et -> canlı görüntü, sayılmış video, sonuç kartları, grafik, ısı haritası
  📈 Model Başarısı  eğitilen modelin test sonuçları ve eğitim grafikleri
  ℹ️ Proje Hakkında  sistemin adımları, veri seti, kullanılan teknolojiler

Hız: model Intel ekran kartında (OpenVINO) çalışır ve 30 fps videoda her 2. kare analiz edilir.
Aynı video daha önce analiz edildiyse kayıtlı sonuç hemen gösterilir (önbellek).
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # arayüz kütüphanesi internete kullanım bilgisi göndermesin

import hashlib  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sayim import ALGORITMA_SURUMU, KLASOR, VARSAYILAN_MODEL, model_boyutu, model_yukle, videoyu_isle  # noqa: E402

PROJE = KLASOR.parent
CIKTI = KLASOR / "ciktilar" / "arayuz"
VIDEOLAR = PROJE / "1_videolar"
GRAFIKLER = PROJE / "3_egitim" / "sunum_grafikleri"

ESIK = (10, 20)  # 10'dan az: DÜŞÜK, 10-19: ORTA, 20 ve üstü: YÜKSEK
YATAY, DIKEY = "yatay", "dikey"
# Sarı çizgi sanal bir turnike gibidir: bir yönde geçen "Giriş", öbür yönde geçen "Çıkış" sayılır.
YONLER = {YATAY: ("Giriş ↓", "Çıkış ↑"), DIKEY: ("Giriş →", "Çıkış ←")}
KART_AD = {"Giriş →": "Giriş (çizgiyi soldan sağa geçen)", "Çıkış ←": "Çıkış (çizgiyi sağdan sola geçen)",
           "Giriş ↓": "Giriş (çizgiyi yukarıdan aşağı geçen)", "Çıkış ↑": "Çıkış (çizgiyi aşağıdan yukarı geçen)"}
RENK = {"DÜŞÜK": "#16a34a", "ORTA": "#ea8a00", "YÜKSEK": "#dc2626"}
SN_BASINA_ISLEM = 1.2  # 1 sn video ≈ 1,2 sn işlem (pilde, ekran kartıyla); prize takılıyken daha hızlı

# ---------------------------------------------------------------------------------------------
# GÖRÜNÜM: sayfanın renkleri, kartlar, ilerleme çubuğu (CSS) ve sekmelerdeki açıklama metinleri
# ---------------------------------------------------------------------------------------------
CSS = """
.gradio-container {max-width: 1280px !important; margin: auto}
.ust {background: linear-gradient(120deg,#4338ca 0%,#7c3aed 55%,#db2777 100%); border-radius: 22px;
      padding: 26px 30px; color: #fff; box-shadow: 0 10px 30px rgba(79,70,229,.25)}
.ust h1 {margin: 0; font-size: 2rem; font-weight: 800; color: #fff}
.ust p {margin: 6px 0 14px; font-size: 1.05rem; opacity: .92; color: #fff}
.ust .satir {display: flex; gap: 16px; align-items: center}
.ust .logo {font-size: 2.8rem; background: rgba(255,255,255,.18); border-radius: 18px; padding: 6px 14px}
.rozet {display: inline-block; background: rgba(255,255,255,.2); border: 1px solid rgba(255,255,255,.35);
        border-radius: 999px; padding: 4px 12px; margin: 3px 4px 0 0; font-size: .85rem; font-weight: 600}
.baslik2 {font-size: 1.15rem; font-weight: 800; margin: 4px 0; color: #312e81}
.kutu {border-radius: 18px !important; box-shadow: 0 4px 18px rgba(30,27,75,.08) !important}
#basla {font-size: 1.35rem; font-weight: 800; padding: 16px; border-radius: 16px;
        background: linear-gradient(90deg,#4f46e5,#7c3aed) !important; color: #fff !important; border: none}
#basla:hover {filter: brightness(1.08); transform: translateY(-1px)}
.durum {position: relative; background: #eef2ff; border-radius: 14px; overflow: hidden; height: 54px;
        border: 1px solid #c7d2fe}
.durum .bar {position: absolute; inset: 0 auto 0 0; background: linear-gradient(90deg,#a5b4fc,#c4b5fd);
             transition: width .4s}
.durum span {position: relative; display: block; line-height: 54px; text-align: center; font-weight: 700;
             color: #312e81; font-size: 1.02rem}
.ozet {border-radius: 18px; padding: 20px; color: #fff; text-align: center; font-size: 1.45rem; margin: 4px 0 14px;
       box-shadow: 0 8px 22px rgba(0,0,0,.12)}
.ozet b {font-size: 2.1rem}
.ozet small {display: block; font-size: .9rem; opacity: .9; margin-top: 4px}
.kartlar {display: grid; grid-template-columns: repeat(3,1fr); gap: 14px}
.kartlar.dort {grid-template-columns: repeat(4,1fr)}
.kart {border-radius: 16px; padding: 16px 10px; text-align: center; background: #fff;
       border: 1px solid #e0e7ff; box-shadow: 0 3px 12px rgba(30,27,75,.06)}
.kart .ikon {font-size: 1.5rem}
.kart .sayi {font-size: 2.1rem; font-weight: 800; color: #4338ca; line-height: 1.15}
.kart .ad {font-size: .92rem; color: #475569}
.bos {text-align: center; color: #64748b; padding: 28px; border: 2px dashed #c7d2fe; border-radius: 16px;
      background: #f8faff}
.akis {display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; justify-content: center; margin: 8px 0 4px}
.akis .adim {background: #fff; border: 1px solid #e0e7ff; border-radius: 14px; padding: 12px; width: 165px;
             text-align: center; box-shadow: 0 3px 10px rgba(30,27,75,.06)}
.akis .adim b {display: block; color: #4338ca; margin: 4px 0}
.akis .adim small {color: #475569}
.akis .ok {align-self: center; font-size: 1.6rem; color: #a5b4fc}
button[role="tab"] {font-size: 1.05rem !important; font-weight: 700 !important; padding: 10px 18px !important}
@media (max-width: 800px) {.kartlar, .kartlar.dort {grid-template-columns: repeat(2,1fr)}}
"""

UST = """
<div class="ust"><div class="satir"><div class="logo">👥</div><div>
<h1>Akıllı İnsan Sayım ve Yoğunluk Analizi</h1>
<p>Videodaki insanları yapay zekâ ile bulur, takip eder, sayar ve kalabalığın yoğunluğunu ölçer.</p>
<span class="rozet">🧠 Kendi eğittiğimiz YOLOv8s</span><span class="rozet">🎯 mAP50 %94,1</span>
<span class="rozet">🔗 ByteTrack takip</span><span class="rozet">🟨 Sanal sayım çizgisi</span>
<span class="rozet">⚡ OpenVINO ile ekran kartında</span>
</div></div></div>
"""

ACIKLAMA = f"""
- 🟦 **Mavi kutu:** Modelin bulduğu her insan. &nbsp; 🟩 **Yeşil kutu:** Sarı çizgiyi geçtiği için **sayılmış** insan.
- 🟨 **Sarı çizgi (sanal sayım çizgisi):** Bir kişinin ayağı çizginin bir yanından öbür yanına geçince **1 kez** sayılır.
  Çizgiyi sistem **kendisi** koyar: videonun ilk saniyelerinde insanların çoğu sağa/sola yürüyorsa çizgi **dikey** olur
  ve ekranın ortasına konur; çoğu kameraya doğru (yukarı/aşağı) yürüyorsa çizgi **yatay** olur.
- 🚦 **Yoğunluk:** Ekranda aynı anda kaç kişi olduğuna göre: **{ESIK[0]}'dan az → DÜŞÜK**,
  **{ESIK[0]}–{ESIK[1] - 1} → ORTA**, **{ESIK[1]} ve üstü → YÜKSEK**.
- 🔥 **Isı haritası:** Video boyunca insanların en çok bulunduğu yerler kırmızı, az bulunduğu yerler mavi görünür.
- 🚪 **Giriş / Çıkış:** Sarı çizgi sanal bir **turnike** gibidir. Çizgiyi bir yönde geçen **giriş**, öbür yönde geçen
  **çıkış** sayılır. Çizgiyi geçmeyenler de kaybolmaz: onlar **ekrandaki kişi sayısında** ve yoğunlukta sayılır.
- 🔁 **Biri önüne geçince ne olur?** Arkada kalan kişiyi model bir an göremez. Sistem o kişiyi unutmaz:
  yeniden göründüğünde **konumuna, yürüme yönüne ve kıyafet rengine** bakarak tanır ve **eski kaydına bağlar.**
  Böylece aynı kişi **tekrar sayılmaz**, saklandığı sırada çizgiyi geçtiyse de **kaçırılmaz.**
"""

PROJE_HAKKINDA = """
<div class="akis">
 <div class="adim">🎥<b>1. Video</b><small>Kare kare okunur</small></div><div class="ok">➜</div>
 <div class="adim">🧠<b>2. Tespit</b><small>Kendi eğittiğimiz YOLOv8s her karede insanları bulur</small></div><div class="ok">➜</div>
 <div class="adim">🔗<b>3. Takip</b><small>ByteTrack her kişiye bir numara verip kareler arasında izler</small></div><div class="ok">➜</div>
 <div class="adim">🟨<b>4. Sayım</b><small>Sanal çizgiyi geçenler yönüne göre sayılır</small></div><div class="ok">➜</div>
 <div class="adim">🚦<b>5. Yoğunluk</b><small>Anlık kişi sayısına göre Düşük / Orta / Yüksek</small></div><div class="ok">➜</div>
 <div class="adim">📊<b>6. Sonuç</b><small>İşlenmiş video, grafik, ısı haritası, Excel dosyaları</small></div>
</div>
"""

PROJE_METIN = """
### 📚 Veri seti (kendimiz hazırladık)
| | |
|---|---|
| Kaynak | Pexels'ten indirilen **24 kalabalık videosu** (metro, yaya geçidi, cadde, kampüs, havalimanı...) |
| Kare çıkarma | Her videodan **0,5 saniyede bir** kare |
| Etiketleme | Roboflow'da **tek sınıf: `person`**, kutu (bounding box) etiketleme |
| Boyut | **1184 görüntü** → eğitim 839 / doğrulama 161 / test 184 |
| Test seti | Modelin eğitimde **hiç görmediği 3 video** (yaz_yaya_gecidi, bugis_metro, istiklal) |

### 🛠️ Kullanılan teknolojiler
| Görev | Araç |
|---|---|
| İnsan tespiti | **YOLOv8s** (Ultralytics) – Google Colab T4 ekran kartında 73 epoch eğitildi |
| Takip | **ByteTrack** (ayarları kalabalık için özelleştirildi: `takip_ayari.yaml`) |
| Sayım ve çizim | **OpenCV** – sanal çizgi, ayak noktası, kutu çizimi |
| Hızlandırma | **OpenVINO** – model Intel ekran kartında ~6 kat hızlı çalışır |
| Arayüz | **Gradio** |

### 🔍 Sayım nasıl çalışır?
1. Her kişinin **ayak noktası** (kutunun alt ortası) alınır ve titremesin diye yumuşatılır.
2. Kişi çizginin hangi tarafında **ilk görüldüyse** o taraf kaydedilir.
3. Kişi **öbür tarafta** görülünce, geçiş yönüne göre **1 kez** sayılır (aynı kişi tekrar sayılmaz).
4. Çizgiye çok yakınken karar verilmez (**güvenlik payı**), böylece çizgide duran kişi yanlışlıkla sayılmaz.
5. **Yeniden tanıma:** Biri önüne geçip kaybolan kişi 2 saniye içinde yakında, aynı yöne yürürken ve **benzer
   kıyafet rengiyle** (gövde + bacak renk histogramı) yeniden görünürse **eski kaydına bağlanır**: aynı numara,
   tekrar sayım yok. Emin olamazsa eşleştirmez (yanlış kişiyle birleştirmek, hiç birleştirmemekten daha zararlı).
   Bu ayarlar tek bir videoya göre değil, **24 videoda 2141 "yapay saklanma" testiyle** seçildi
   (kişi bir an gizlenip sistemin onu doğru tanıyıp tanımadığı ölçüldü): yanlış kişiyle eşleştirme **%2,3**.
6. Takip numarası başka birine atlarsa (ani sıçrama) bu **yeni kişi** kabul edilir.
"""


# ---------------------------------------------------------------------------------------------
# SAYIM ÇİZGİSİNİN OTOMATİK YERLEŞTİRİLMESİ
# ---------------------------------------------------------------------------------------------
def cizgi_hesapla(tip, konum):
    """Çizgi tipini ve yerini (%) sayim.py'nin beklediği iki uç noktaya (0-1 oranı) çevirir."""
    k = konum / 100
    if tip == YATAY:
        return (1.0, k, 0.0, k)  # 1. yön = yukarıdan aşağı geçiş
    return (k, 0.0, k, 1.0)      # 1. yön = soldan sağa geçiş


def otomatik_cizgi(video, sure=4.0):
    """Videonun ilk saniyelerinde insanları takip edip çoğunun hangi yöne yürüdüğüne bakar.
    Her kişi bir oy verir (kameraya yakın, hızlı görünen kişiler sonucu tek başına belirlemesin diye).
    Döner: (tip, konum %) -> çizginin yönü ve yeri."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    adim = max(1, round(fps / 8))           # saniyede ~8 kare yeterli
    # yön bulmak için küçük boyut yeterli ve hızlı; yatay videoda yatay biçimli model (boş dolgu yok)
    model, _ = model_yukle(VARSAYILAN_MODEL, 640, yatay=cap.get(cv2.CAP_PROP_FRAME_WIDTH) / max(H, 1) >= 1.7)
    boyut = model_boyutu(model, 640)
    izler, i = {}, 0                                  # takip no -> [(ayak x, ayak y oranı), ...]
    while i < fps * sure:
        if i % adim:                        # bakılmayan kareyi çözmeden geç
            if not cap.grab():
                break
            i += 1
            continue
        ok, kare = cap.read()
        if not ok:
            break
        if kare.shape[0] > 720:
            kare = cv2.resize(kare, (int(kare.shape[1] * 720 / kare.shape[0]), 720))
        r = model.track(kare, persist=True, imgsz=boyut, conf=0.25, classes=[0], verbose=False,
                        tracker=str(KLASOR / "takip_ayari.yaml"))[0]
        if r.boxes is not None and r.boxes.id is not None:
            for (x1, y1, x2, y2), tid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
                izler.setdefault(tid, []).append(((x1 + x2) / 2, y2 / kare.shape[0]))
        i += 1
    cap.release()
    kare_h = min(H, 720)                    # y oranını tekrar piksele çevirmek için
    yana, ayak_y = [], []
    for iz in izler.values():
        ayak_y += [p[1] for p in iz]
        if len(iz) >= 6:                    # en az ~0,75 sn görülen kişi oy verir
            # yatay hareket dikey hareketten büyükse bu kişi "yana yürüyor"
            yana.append(abs(iz[-1][0] - iz[0][0]) > abs(iz[-1][1] - iz[0][1]) * kare_h)
    if not ayak_y:
        return YATAY, 78
    if yana and np.mean(yana) > 0.5:       # çoğu sağa/sola yürüyor -> dikey çizgi, ortada
        return DIKEY, 50
    # çoğu kameraya doğru / kameradan uzağa yürüyor -> yatay çizgi, insanların en çok yürüdüğü yükseklikte
    return YATAY, int(np.clip(np.percentile(ayak_y, 60) * 100, 30, 90))


# ---------------------------------------------------------------------------------------------
# YARDIMCI FONKSİYONLAR: video bilgisi, sonuç kartları, ilerleme çubuğu
# ---------------------------------------------------------------------------------------------
def dosya_ozeti(yol):
    """Videonun içeriğinden kısa bir kimlik üretir (aynı video = aynı kimlik, adı farklı olsa bile)."""
    h = hashlib.md5()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 22), b""):
            h.update(parca)
    return h.hexdigest()[:12]


def video_bilgisi(video):
    """Video yüklenince süresini ve analizin yaklaşık ne kadar süreceğini yazar."""
    if not video:
        return ""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    sure = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()
    tahmin = sure * SN_BASINA_ISLEM
    tahmin_yazi = f"{tahmin:.0f} saniye" if tahmin < 90 else f"{tahmin / 60:.0f} dakika"
    return (f"🎞️ Video **{sure:.0f} saniye**. Analiz yaklaşık **{tahmin_yazi}** sürer "
            "(bilgisayar prize takılıysa daha hızlı). Hazırsan **Analiz Et**'e bas.")


def kart(ikon, sayi, ad):
    """Tek bir sonuç kartının HTML'i (ikon, büyük sayı, açıklama)."""
    return f'<div class="kart"><div class="ikon">{ikon}</div><div class="sayi">{sayi}</div><div class="ad">{ad}</div></div>'


def durum_html(oran, yazi):
    """İlerleme çubuğu: oran 0-1 arası (doluluk), yazi = çubuğun üstündeki metin."""
    return f'<div class="durum"><div class="bar" style="width:{oran * 100:.0f}%"></div><span>{yazi}</span></div>'


def sonuc_html(v, onbellekten=False):
    """Analiz sonucundan özet şeridi + 6 sonuç kartı ve grafik tablosu üretir."""
    kayit = pd.DataFrame(v["kayitlar"], columns=["Saniye", "Kişi sayısı", "Yoğunluk", "y1", "y2"])
    son = kayit.iloc[-1]
    enc = kayit.loc[kayit["Kişi sayısı"].idxmax()]   # en kalabalık saniye
    ok1, ok2 = ("➡️", "⬅️") if v["tip"] == DIKEY else ("⬇️", "⬆️")
    ad1, ad2 = v["yonler"]
    not_ = ("⚡ Bu video daha önce analiz edilmişti, kayıtlı sonuç gösteriliyor." if onbellekten
            else f"Analiz {v['islem_suresi']:.0f} saniyede tamamlandı.")
    return (f'<div class="ozet" style="background:{RENK.get(son["Yoğunluk"], "#666")}">'
            f'Videonun sonunda ekranda <b>{int(son["Kişi sayısı"])} kişi</b> var &nbsp;·&nbsp; '
            f'Yoğunluk: <b>{son["Yoğunluk"]}</b><small>{not_}</small></div>'
            '<div class="kartlar">'
            + kart("👥", f"{kayit['Kişi sayısı'].mean():.0f}", "Ortalama kişi sayısı")
            + kart("📈", int(enc["Kişi sayısı"]), f"En kalabalık an ({int(enc['Saniye'])}. saniye)")
            + kart("🚦", kayit["Yoğunluk"].value_counts().idxmax(), "Video boyunca çoğunlukla yoğunluk")
            + kart(ok1, v["sayac"][ad1], KART_AD[ad1])
            + kart(ok2, v["sayac"][ad2], KART_AD[ad2])
            + kart("🔁", v.get("birlestirme", 0), "Kez biri önüne geçip kaybolan kişi<br>yeniden tanındı (tekrar sayılmadı)")
            + "</div>"), kayit[["Saniye", "Kişi sayısı"]]


def bitis(v, onbellekten=False):
    """Analiz bitince ekrandaki 7 alanın yeni hâli: canlı resmi gizle, sonuç videosunu, kartları, grafiği,
    ısı haritasını ve dosyaları göster."""
    html, tablo = sonuc_html(v, onbellekten)
    return (gr.Image(visible=False), gr.Video(value=v["video"], visible=True),
            durum_html(1, "✅ Analiz tamamlandı"), html,
            gr.LinePlot(value=tablo, visible=True), gr.Image(value=v["isi"], visible=True),
            gr.File(value=[f for f in (v["zaman"], v.get("gecisler"), v["ozet"]) if f], visible=True))


# ---------------------------------------------------------------------------------------------
# ANALİZ: "Analiz Et" düğmesine basılınca çalışır
# ---------------------------------------------------------------------------------------------
def analiz(video, onbellek_kullan):
    """1) Video daha önce analiz edildiyse kayıtlı sonucu gösterir.
    2) Değilse: yürüme yönüne bakıp çizgiyi yerleştirir, videoyu arka planda işler,
       bu sırada ekrana canlı görüntü ve ilerleme gönderir (yield), bitince sonuçları gösterir."""
    if not video:
        raise gr.Error("Önce soldaki alana bir video yükle.")
    kimlik = dosya_ozeti(video)                 # her video kendi klasörüne kaydedilir: ciktilar/arayuz/<kimlik>/
    klasor = CIKTI / kimlik
    kayit_dosyasi = klasor / "sonuc.json"
    if onbellek_kullan and kayit_dosyasi.exists():
        v = json.loads(kayit_dosyasi.read_text(encoding="utf-8"))
        # Kayıt eski bir sayım yöntemiyle yapıldıysa ya da dosyaları silindiyse yeniden analiz et
        if v.get("surum") == ALGORITMA_SURUMU and all(Path(v[k]).exists() for k in ("video", "isi", "zaman", "ozet")):
            yield bitis(v, onbellekten=True)
            return

    bos = gr.update()
    yield (gr.Image(value=None, visible=True), gr.Video(visible=False),
           durum_html(0.02, "🔎 İnsanların yürüme yönüne bakılıyor, sayım çizgisi yerleştiriliyor..."),
           bos, bos, bos, bos)
    tip, konum = otomatik_cizgi(video)
    ad1, ad2 = YONLER[tip]
    cap = cv2.VideoCapture(video)
    atla = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25) / 15))  # saniyede ~15 kare analiz
    cap.release()

    canli = {"kare": None, "oran": 0.0, "yazi": ""}   # işleyen kodun en son gönderdiği kare ve durum

    def canli_kare(kare, oran, anlik, seviye, sayac):
        canli["kare"], canli["oran"] = kare, oran
        canli["yazi"] = (f"⏳ Analiz ediliyor %{oran * 100:.0f} &nbsp;·&nbsp; Şu an {anlik} kişi ({seviye})"
                         f" &nbsp;·&nbsp; {ad1}: {sayac[ad1]} &nbsp;·&nbsp; {ad2}: {sayac[ad2]}")

    kutu, basla = {}, time.time()

    def calistir():
        try:
            kutu["sonuc"] = videoyu_isle(video, cizgi_hesapla(tip, konum), (ad1, ad2), esik=ESIK, cikti=klasor,
                                         numara=False, canli=canli_kare, atla=atla, ilerleme=lambda o, y: None)
        except Exception as e:  # hatayı arayüzde göstermek için
            kutu["hata"] = e

    # Video ayrı bir iş parçacığında işlenir; bu döngü de saniyede ~3 kez ekrana canlı kareyi gönderir.
    is_parcacigi = threading.Thread(target=calistir, daemon=True)
    is_parcacigi.start()
    while is_parcacigi.is_alive():
        time.sleep(0.35)
        if canli["kare"] is not None:
            kare = canli["kare"]
            h, w = kare.shape[:2]
            kucuk = cv2.resize(kare, (854, int(854 * h / w))) if w > 854 else kare
            yield (cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB), bos, durum_html(canli["oran"], canli["yazi"]),
                   bos, bos, bos, bos)
    if "hata" in kutu:
        raise gr.Error(f"Analiz sırasında hata: {kutu['hata']}")
    r = kutu["sonuc"]
    v = {"video": str(r["video"]), "isi": str(r["isi"]), "zaman": str(r["zaman"]), "ozet": str(r["ozet"]),
         "kayitlar": r["kayitlar"], "sayac": r["sayac"], "sure": r["sure"], "tip": tip, "yonler": [ad1, ad2],
         "islem_suresi": time.time() - basla, "birlestirme": r["birlestirme"], "kisi_sayisi": r["kisi_sayisi"],
         "gecisler": str(r["gecisler"]), "surum": ALGORITMA_SURUMU}
    if not v["kayitlar"]:
        raise gr.Error("Videodan kare okunamadı, başka bir video dene.")
    kayit_dosyasi.write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    yield bitis(v)


# ---------------------------------------------------------------------------------------------
# MODEL BAŞARISI SEKMESİ: sayılar şu dosyalardan gelir ->
#   3_egitim/sunum_grafikleri/0_sonuclar.txt (P, R, mAP), ciktilar/cizgi_sayimi_dogrulugu.txt,
#   ciktilar/video_sayimi_test.txt, ciktilar/yeniden_tanima_testi.txt
# ---------------------------------------------------------------------------------------------
def metrik_kartlari():
    return ('<div class="kartlar dort">'
            + kart("🎯", "%90,7", "Precision (kesinlik)<br><small>Bulduğu kutuların doğru olma oranı</small>")
            + kart("🔍", "%88,1", "Recall (duyarlılık)<br><small>Gerçek insanların bulunma oranı</small>")
            + kart("🏆", "%94,1", "mAP50<br><small>Genel tespit başarısı</small>")
            + kart("📐", "%78,0", "mAP50-95<br><small>Kutuların ne kadar tam oturduğu</small>")
            + "</div><br><div class=\"kartlar dort\">"
            + kart("🟨", "%96,2", "Çizgi sayımı doğruluğu<br><small>Metro videosu: elle 26 geçiş, sistem 25</small>")
            + kart("🧮", "%91,2", "Anlık kişi sayısı doğruluğu<br><small>Tam sistem (tespit + takip), 3 test videosu</small>")
            + kart("±", "1,53", "Ortalama sayım hatası<br><small>Her an için kişi; eksik/fazla eğilimi yok</small>")
            + kart("🔁", "%2,3", "Yeniden tanımada yanlış kişi<br><small>24 videoda 2141 yapay saklanma testi</small>")
            + "</div>")


def galeri():
    """Model Başarısı sekmesindeki grafikler ve altlarındaki Türkçe adlar."""
    adlar = {"1_egitim_egrileri.png": "Eğitim eğrileri (73 epoch)", "3_PR_egrisi_test.png": "Precision-Recall eğrisi",
             "4_F1_egrisi_test.png": "F1 eğrisi", "2_karisiklik_matrisi_test.png": "Karışıklık matrisi",
             "5_test_gercek_etiketler.jpg": "Test: gerçek etiketler", "6_test_model_tahminleri.jpg": "Test: model tahminleri",
             "9_model_tahmini_bugis_metro.jpg": "Tahmin: metro", "8_model_tahmini_yaz_yaya_gecidi.jpg": "Tahmin: yaya geçidi",
             "10_model_tahmini_istiklal.jpg": "Tahmin: İstiklal", "7_etiket_dagilimi.jpg": "Etiket dağılımı"}
    return [(str(GRAFIKLER / d), a) for d, a in adlar.items() if (GRAFIKLER / d).exists()]


# ---------------------------------------------------------------------------------------------
# SAYFA DÜZENİ: üç sekme ve içlerindeki alanlar
# ---------------------------------------------------------------------------------------------
with gr.Blocks(title="Akıllı İnsan Sayım") as uygulama:
    gr.HTML(UST)
    with gr.Tabs():
        with gr.Tab("🎥 Video Analizi"):
            with gr.Row(equal_height=True):
                with gr.Column(elem_classes="kutu"):
                    gr.HTML('<div class="baslik2">📤 1. Videoyu yükle</div>')
                    video = gr.Video(sources=["upload"], show_label=False, height=400)
                    bilgi = gr.Markdown()
                    ornekler = [str(VIDEOLAR / f) for f in ["bugis_metro.mp4", "yaz_yaya_gecidi.mp4"]
                                if (VIDEOLAR / f).exists()]
                    if ornekler:
                        gr.Examples(ornekler, inputs=video, label="Video yoksa bir örneğe tıkla")
                with gr.Column(elem_classes="kutu"):
                    gr.HTML('<div class="baslik2">✅ 2. Sayılmış video</div>')
                    canli_resim = gr.Image(show_label=False, interactive=False, height=400,
                                           placeholder="Analiz başlayınca canlı görüntü burada akar")
                    sonuc_video = gr.Video(show_label=False, interactive=False, height=400, visible=False)

            basla = gr.Button("▶  Analiz Et", variant="primary", elem_id="basla")
            onbellek = gr.Checkbox(value=True, label="⚡ Bu video daha önce analiz edildiyse kayıtlı sonucu hemen göster")
            durum = gr.HTML(durum_html(0, "Video yükle ve Analiz Et'e bas"))

            gr.HTML('<div class="baslik2">📊 3. Sonuç</div>')
            ozet = gr.HTML('<div class="bos">Analiz bitince sonuçlar burada görünecek.</div>')
            with gr.Row(equal_height=True):
                grafik = gr.LinePlot(x="Saniye", y="Kişi sayısı", label="Her saniye ekrandaki kişi sayısı",
                                     height=330, visible=False)
                isi = gr.Image(label="🔥 Yoğunluk ısı haritası (insanların en çok bulunduğu yerler)",
                               interactive=False, height=330, visible=False)
            with gr.Accordion("ℹ️ Videodaki işaretler ne anlama geliyor?", open=True):
                gr.Markdown(ACIKLAMA)
            dosyalar = gr.File(label="📁 Sonuç dosyaları (Excel ile açılır)", file_count="multiple", visible=False)

        with gr.Tab("📈 Model Başarısı"):
            gr.HTML('<div class="baslik2">🧠 Kendi eğittiğimiz modelin test sonuçları</div>')
            gr.Markdown("Model, eğitimde **hiç görmediği** 3 videodan alınan 184 görüntüde test edildi.")
            gr.HTML(metrik_kartlari())
            gr.HTML('<br><div class="baslik2">📉 Eğitim ve test grafikleri</div>')
            gr.Gallery(galeri(), columns=3, height=620, object_fit="contain", show_label=False)

        with gr.Tab("ℹ️ Proje Hakkında"):
            gr.HTML('<div class="baslik2">⚙️ Sistem nasıl çalışıyor?</div>' + PROJE_HAKKINDA)
            gr.Markdown(PROJE_METIN)

    # Olaylar: video yüklenince süresini yaz; düğmeye basınca analiz() çalışsın ve 7 alanı güncellesin
    video.change(video_bilgisi, video, bilgi)
    basla.click(analiz, [video, onbellek], [canli_resim, sonuc_video, durum, ozet, grafik, isi, dosyalar],
                show_progress="hidden")


if __name__ == "__main__":
    if not VARSAYILAN_MODEL.exists():
        raise SystemExit(f"Model bulunamadı: {VARSAYILAN_MODEL}")
    CIKTI.mkdir(parents=True, exist_ok=True)

    def isindir():  # modelleri ekran kartında önceden hazırla: ilk analiz beklemeden başlasın
        for boyut in (640, 960):
            for yatay in (True, False):          # yatay videolar için yatay, diğerleri için kare model
                m = model_yukle(VARSAYILAN_MODEL, boyut, yatay=yatay)[0]
                m.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=model_boyutu(m, boyut), verbose=False)
    threading.Thread(target=isindir, daemon=True).start()
    uygulama.queue().launch(inbrowser=os.environ.get("ARAYUZ_TARAYICI", "1") == "1",
                            allowed_paths=[str(PROJE)],
                            theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="violet",
                                                 font=["Segoe UI", "system-ui", "sans-serif"]),
                            css=CSS)
