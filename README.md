# Akıllı İnsan Sayım ve Yoğunluk Analiz Sistemi

Videodaki insanları **kendi veri setimizle eğitilmiş YOLOv8s** modeliyle bulan, **ByteTrack** ile takip eden, biri önüne geçince kişiyi **yeniden tanıyan**, sanal bir çizgiden geçenleri **giriş/çıkış** olarak bir kez sayan ve kalabalığın **yoğunluğunu** (DÜŞÜK / ORTA / YÜKSEK + ısı haritası) ölçen bir bilgisayarlı görü sistemi.

YMH463 dönem projesi · Fırat Üniversitesi Teknoloji Fakültesi, Yazılım Mühendisliği Bölümü

## Kısaca

1. **Veri seti:** 24 videodan 1184 görüntü çıkardık ve içlerindeki 20.010 insanı kutuyla etiketledik.
2. **Model:** YOLOv8s modelini bu veri setiyle eğittik. Model, hiç görmediği test videolarında insanları %94,1 başarıyla (mAP50) buluyor.
3. **Sistem:** Video yüklenince model her karede insanları bulur, ByteTrack her kişiye bir numara verir, biri önüne geçince kişi yeniden tanınır, sarı çizgiyi geçenler giriş/çıkış olarak bir kez sayılır ve kalabalık DÜŞÜK / ORTA / YÜKSEK olarak gösterilir.
4. **Sonuç:** Anlık kişi sayısı %91,2, giriş/çıkış sayımı %96,2 doğru.

---

## İçindekiler
1. [Sonuçlar](#1-sonuçlar)
2. [Veri seti](#2-veri-seti)
3. [Model eğitimi](#3-model-eğitimi)
4. [Video analiz sistemi](#4-video-analiz-sistemi)
5. [Kurulum ve çalıştırma](#5-kurulum-ve-çalıştırma)
6. [Değerlendirme kodları](#6-değerlendirme-kodları)
7. [Klasör yapısı](#7-klasör-yapısı)
8. [Kaynaklar](#8-kaynaklar)

---

## 1. Sonuçlar

**Modelin testi** (eğitimde hiç kullanılmayan 3 videodan 184 görüntü):

| Bölüm | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Doğrulama | 0,933 | 0,840 | 0,938 | 0,799 |
| **Test** | **0,907** | **0,881** | **0,941** | **0,780** |

**Sistemin testi:**

| Ölçüm | Sonuç |
|---|---|
| Anlık kişi sayısı (3 test videosu, her an etiketle karşılaştırma) | **%91,2** doğru (ortalama hata 1,53 kişi) |
| Videolara göre | Metro %92,2 · Yaya geçidi %92,9 · İstiklal %84,7 |
| Giriş/çıkış sayımı (metro videosu, elle sayımla karşılaştırma) | **%96,2** (26 geçişin 25'i; fazla sayma yok) |
| Yeniden tanıma, yanlış kişiyle eşleştirme (24 videoda 2141 yapay saklanma) | **%2,3** (eski ayarla %14,3) |
| Yoğunluk seviyesi (184 test görüntüsü) | **%77** (142/184; DÜŞÜK ile YÜKSEK hiç karışmadı) |
| Hız (dizüstü bilgisayar, OpenVINO) | Kare başına 390 ms → 55 ms; 21 sn'lik video ≈ 21 sn'de işlenir |

---

## 2. Veri seti

Veri seti **bu proje için tarafımızca oluşturulmuştur**. Hazır bir veri seti kullanılmamıştır.

- **Veri setinin kendisi:** ödevle birlikte ayrı bir dosya olarak teslim edilen `..._YMH463_VeriSeti.zip`. Açıldığında `2_veri_seti/` klasörü çıkar; bu klasör proje köküne konunca kodlar doğrudan çalışır.
- **Roboflow'daki kopyası:** https://universe.roboflow.com/betul-zibcu/people-counting-hfr9w (sürüm 1, lisans CC BY 4.0)

### 2.1 Özet

| Özellik | Değer |
|---|---|
| Kaynak | Pexels'ten ücretsiz lisanslı **24 video** (sabit kamera, 1920×1080) |
| Ortam türleri (8) | Metro, havalimanı, tren garı, cadde, meydan, kampüs, alışveriş merkezi (AVM), yaya geçidi |
| Görüntü sayısı | **1184** (1920×1080, JPG) |
| Etiket sayısı | **20.010** insan kutusu (görüntü başına ortalama ~17 kişi) |
| Sınıf | Tek sınıf: `person` (sınıf no 0) |
| Etiket biçimi | YOLO: her görüntü için bir `.txt`, her satır `0 x_merkez y_merkez genişlik yükseklik` (0–1 arası) |
| Ön işleme | Yalnızca otomatik yönlendirme (Roboflow); veri çoğaltma veri setine uygulanmadı (eğitim sırasında yapıldı) |

### 2.2 Nasıl oluşturuldu?

1. **Video toplama:** Farklı ortamlardan, sabit kamerayla çekilmiş, içinde çok sayıda insan olan 24 video seçildi. Adresleri aşağıdaki tabloda ve `ara_dosyalar/ham_kareler/video_listesi.txt` dosyasında.
2. **Kare çıkarma:** Art arda gelen kareler birbirinin neredeyse aynısı olduğu için her videodan **0,5 saniyede bir** kare alındı (`ara_dosyalar/ham_kareler/kare_cikar.py`).
3. **Taslak etiketleme:** Kareler, COCO ile eğitilmiş büyük **YOLOv8x** modeliyle (güven 0,35, IoU 0,6) yalnızca `person` sınıfı için otomatik olarak etiketlendi (`ara_dosyalar/taslak_etiketler/on_etiketle.py`). Bu büyük model yalnızca taslak etiket için kullanıldı; sistemin modeli bu verilerle ayrıca eğitildi.
4. **Kontrol:** Taslak etiketler **Roboflow**'a yüklenip kontrol edildi ve veri seti YOLOv8 biçiminde dışa aktarıldı.
5. **Bölme:** Görüntüler **rastgele değil, videolara göre** bölündü. Aynı videonun kareleri hem eğitimde hem testte olsaydı model test sahnesini önceden görmüş olur ve başarı olduğundan yüksek çıkardı (veri sızıntısı). Test videoları eğitimde **hiç** kullanılmadı.

### 2.3 Bölümler

| Bölüm | Video | Görüntü | İnsan kutusu | Videolar |
|---|---|---|---|---|
| Eğitim (train) | 16 | 839 | 14.196 | ankara_avm, auckland_1–4, bangkok_havalimani, havalimani_koridor, havalimani_salon, havalimani_yuksek, kampus_1–2, leipzig_gar, londra_noel, meydan, tokyo_gecit, yaya_yuksek |
| Doğrulama (valid) | 5 | 161 | 2.602 | londra_seri_1–3, havalimani_gelis, guangzhou |
| Test | 3 | 184 | 3.212 | bugis_metro, yaz_yaya_gecidi, istiklal |
| **Toplam** | **24** | **1184** | **20.010** | |

Klasör düzeni:
```
2_veri_seti/
├── data.yaml            # sınıf adı ve klasör yolları
├── train/images, train/labels
├── valid/images, valid/labels
└── test/images,  test/labels
```

### 2.4 Videoların kaynakları (Pexels)

| Ad | Adres |
|---|---|
| ankara_avm | https://videos.pexels.com/video-files/34892172/14782377_1920_1080_25fps.mp4 |
| auckland_1 | https://videos.pexels.com/video-files/39174355/16669579_1920_1080_25fps.mp4 |
| auckland_2 | https://videos.pexels.com/video-files/38765946/16470856_1920_1080_25fps.mp4 |
| auckland_3 | https://videos.pexels.com/video-files/39174352/16669574_1920_1080_25fps.mp4 |
| auckland_4 | https://videos.pexels.com/video-files/39174354/16669561_1920_1080_25fps.mp4 |
| bangkok_havalimani | https://videos.pexels.com/video-files/30386293/13022086_1920_1080_30fps.mp4 |
| bugis_metro | https://videos.pexels.com/video-files/32416477/13827809_1920_1080_30fps.mp4 |
| guangzhou | https://videos.pexels.com/video-files/38621265/16403598_1920_1080_50fps.mp4 |
| havalimani_gelis | https://videos.pexels.com/video-files/19959735/19959735-hd_1920_1080_24fps.mp4 |
| havalimani_koridor | https://videos.pexels.com/video-files/19959357/19959357-hd_1920_1080_24fps.mp4 |
| havalimani_salon | https://videos.pexels.com/video-files/32649236/13920803_1920_1080_24fps.mp4 |
| havalimani_yuksek | https://videos.pexels.com/video-files/37130584/15730043_1920_1080_24fps.mp4 |
| istiklal | https://videos.pexels.com/video-files/27546197/12164288_1920_1080_30fps.mp4 |
| kampus_1 | https://videos.pexels.com/video-files/36879534/15622873_1920_1080_60fps.mp4 |
| kampus_2 | https://videos.pexels.com/video-files/36878016/15622405_1920_1080_60fps.mp4 |
| leipzig_gar | https://videos.pexels.com/video-files/13272957/13272957-hd_1920_1080_30fps.mp4 |
| londra_noel | https://videos.pexels.com/video-files/10442925/10442925-hd_1920_1080_15fps.mp4 |
| londra_seri_1 | https://videos.pexels.com/video-files/5330874/5330874-hd_1920_1080_30fps.mp4 |
| londra_seri_2 | https://videos.pexels.com/video-files/5330824/5330824-hd_1920_1080_30fps.mp4 |
| londra_seri_3 | https://videos.pexels.com/video-files/5330835/5330835-hd_1920_1080_30fps.mp4 |
| meydan | https://videos.pexels.com/video-files/30507204/13070182_1920_1080_60fps.mp4 |
| tokyo_gecit | https://videos.pexels.com/video-files/38298405/16262175_1920_1080_25fps.mp4 |
| yaya_yuksek | https://videos.pexels.com/video-files/27700659/12208359_1920_1080_60fps.mp4 |
| yaz_yaya_gecidi | https://videos.pexels.com/video-files/38045690/16148473_1920_1080_24fps.mp4 |

### 2.5 Sınırlılıklar

- Etiketler otomatik taslaktan geldiği ve hepsi elle düzeltilmediği için arka planda çok küçük görünen bazı kişiler etiketsizdir.
- Bütün videolar sabit kamerayla çekilmiştir; hareketli kamera görüntüleri yoktur.

---

## 3. Model eğitimi

Not defteri: `3_egitim/insan_sayim_egitim.ipynb` (Google Colab).

| Ayar | Değer |
|---|---|
| Model | YOLOv8s (11,1 M parametre), COCO ağırlıklarından **transfer öğrenme** |
| Girdi boyutu | 960 piksel (uzaktaki küçük insanlar için) |
| Batch | 16 |
| Optimizasyon | AdamW, öğrenme oranı 0,002 (Ultralytics otomatik seçti) |
| Tur (epoch) | 80 hedef, erken durdurma (patience 20) → 73. turda durdu, **en iyi tur 53** |
| Veri çoğaltma | Mozaik, yatay çevirme, ölçekleme (Ultralytics varsayılanları) |
| Donanım / süre | Colab T4 GPU · yaklaşık 41 dakika |

Eğitilmiş model: `4_model/best.pt`.

Yeniden eğitmek için:
- Not defteri veri setini Roboflow'dan indirir. 3. hücreye kendi Roboflow kodunuzu yapıştırın.
- Ya da `2_veri_seti` klasörünü Colab'a yükleyip 3. hücreyi `from types import SimpleNamespace; dataset = SimpleNamespace(location="/content/2_veri_seti")` satırıyla değiştirin.

Eğitim çıktıları (grafikler, `results.csv`, test tahmin örnekleri) `3_egitim/egitim_sonuclari/` klasöründe; sunum ve rapor grafikleri ise `3_egitim/sunum_grafikleri/` klasöründe.

---

## 4. Video analiz sistemi

Ana kod: `5_sayim_sistemi/sayim.py`. Video yüklenince her karede şu beş adım çalışır:

| Adım | Yöntem | Ayrıntı |
|---|---|---|
| 1. Tespit | Eğitilmiş YOLOv8s | Yalnızca `person` sınıfı, 960 piksel, düşük güven eşiği (0,1) takipçiye verilir; Intel ekran kartında OpenVINO ile hızlandırılır |
| 2. Takip | ByteTrack (`takip_ayari.yaml`) | Kalman filtresiyle konum tahmini; güçlü kutular (>0,3) önce, zayıf kutular (0,1–0,3) sonra eşleştirilir; yeni kişi için güven >0,5; kaybolan kişi 90 işlenen kare (~6 sn) hatırlanır. Ek kontrol: bir numara tek karede görüntü boyunun %8'inden fazla zıplarsa numara karışması sayılır |
| 3. Yeniden tanıma | Kendi katmanımız | Takipçi kaybolan kişiye yeni numara verirse: hızla tahmin edilen konuma yakınlık + gövde ve bacak bölgesinin HSV renk histogramı (Bhattacharyya uzaklığı, eşik 0,35). İki aday çok benziyorsa eşleştirme yapılmaz |
| 4. Sayım | Sanal çizgi | Kişinin konumu = kutunun alt ortası (ayak noktası). Kişinin başladığı taraf hatırlanır; öbür tarafa geçince yönüne göre **Giriş** ya da **Çıkış** olarak **bir kez** sayılır. Çizgi çevresinde tampon bölge vardır. Çizgi, ilk 4 saniyedeki yürüme yönüne göre otomatik yerleştirilir |
| 5. Yoğunluk | Kural tabanlı | Anlık kişi sayısı = son 1 saniyedeki kutu sayılarının **ortancası (medyan)**. 10'dan az **DÜŞÜK**, 10–19 **ORTA**, 20 ve üstü **YÜKSEK**. Ayak noktalarından ısı haritası (8×8 piksel ızgara + Gauss bulanıklaştırma) |

**Çıktılar:**
- Sayılmış video (`_sonuc.mp4`)
- Saniye saniye kişi, yoğunluk ve giriş/çıkış (`_zaman.csv`)
- Geçiş listesi (`_gecisler.csv`)
- Kişi izleri (`_izler.csv`)
- Özet (`_ozet.txt`)
- Isı haritası (`_isi_haritasi.jpg`)

**Arayüz:** `5_sayim_sistemi/arayuz.py` (Gradio). Video yüklenir, "Analiz Et"e basılır. Sayım canlı izlenir; sonunda sonuç kartları, zaman grafiği ve ısı haritası gösterilir.

---

## 5. Kurulum ve çalıştırma

**Gereksinimler:** Windows 10/11, Python 3.10 veya üstü. Ekran kartı gerekmez; Intel ekran kartı varsa OpenVINO kullanılır, yoksa işlem işlemcide (CPU) yapılır.

### En kolay yol (Windows)
`ARAYUZU_AC.bat` dosyasına çift tıklayın.
- İlk açılışta gerekli paketler `%LOCALAPPDATA%\AkilliInsanSayim\venv` içine bir kez kurulur; bu birkaç dakika sürer.
- Sonra tarayıcıda arayüz açılır. Kendiliğinden açılmazsa: http://127.0.0.1:7860

### Komut satırı
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

cd 5_sayim_sistemi
python arayuz.py                                   # arayüz
python sayim.py video.mp4                          # tek video; çıktılar ciktilar/ klasörüne
python sayim.py video.mp4 --goster --esik 10 20    # işlerken göster, yoğunluk eşikleri
```

Ayrıntılı adımlar: `5_sayim_sistemi/NASIL_CALISTIRILIR.txt`.

### Hız hakkında not
Sonuçlardaki hız (kare başına 55 ms), modelin Intel ekran kartında **OpenVINO** ile çalıştırılmasıyla ölçüldü. Dosya boyutu küçük kalsın diye teslimde yalnızca `4_model/best.pt` var. Bu durumda sistem PyTorch ile işlemcide (CPU) çalışır; sonuçlar aynıdır ama işlem daha yavaştır. OpenVINO modelini oluşturmak için:
```bash
yolo export model=4_model/best.pt format=openvino imgsz=960
```
Oluşan `4_model/best_openvino_model` klasörünün adını `best_960_openvino_model` yapın. Sistem bu klasörü bulursa ve bilgisayarda Intel ekran kartı varsa onu otomatik kullanır.

---

## 6. Değerlendirme kodları

Bu kodlar `5_sayim_sistemi/` klasöründedir. Veri setinin (`2_veri_seti/`) proje kökünde olması gerekir. Sonuçlar `5_sayim_sistemi/ciktilar/` klasörüne `.txt` / `.csv` olarak yazılır.

| Kod | Ne ölçer | Sonuç |
|---|---|---|
| `degerlendir_kisi_sayisi.py` | Model tek tek test görüntülerinde kişi sayısını ve yoğunluk seviyesini ne kadar doğru buluyor | kişi sayısı %89,9 · yoğunluk %77 |
| `degerlendir_video_sayimi.py` | Tam sistem (tespit + takip) test videolarında anlık kişi sayısı | %91,2 |
| `degerlendir_cizgi_sayimi.py` | Çizgi sayımını elle sayımla (`elle_sayim.csv`) karşılaştırır. Sistemin sayıları arayüzün kaydettiği sonuçtan okunur; bu yüzden video önce arayüzde bir kez analiz edilmelidir | %96,2 |
| `yeniden_tanima_testi.py` | 24 videoda 2141 yapay saklanma ile yeniden tanıma | yanlış kişi %2,3 |
| `elle_sayim_hazirla.py` | Elle sayım için video hazırlar: orijinal videonun üstüne sayım çizgisini, yön oklarını ve büyük bir süre sayacını çizer. Kutu çizmez; böylece sayan kişi sistemin sonucunu görmeden sayar | — |

`degerlendir_video_sayimi.py`, `yeniden_tanima_testi.py` ve `elle_sayim_hazirla.py` kaynak videolara (`1_videolar/`) ihtiyaç duyar. Bu videolar boyutları büyük olduğu için teslim dosyalarına eklenmedi; 2.4'teki adreslerden indirilip `1_videolar/` klasörüne tablodaki adlarla (örneğin `bugis_metro.mp4`) konabilir.

---

## 7. Klasör yapısı

```
Akilli_Insan_Sayim/
├── README.md                  # bu dosya
├── requirements.txt           # Python paketleri
├── ARAYUZU_AC.bat             # arayüzü açar (çift tıkla)
├── 2_veri_seti/               # veri seti (ayrı teslim: ..._VeriSeti.zip)
├── 3_egitim/
│   ├── insan_sayim_egitim.ipynb   # Colab'da eğitim
│   ├── insan_sayim_sunum.ipynb    # sonuç grafikleri
│   ├── egitim_sonuclari/          # eğitim ve test çıktıları
│   └── sunum_grafikleri/          # rapor/sunum grafikleri, 0_sonuclar.txt
├── 4_model/
│   └── best.pt                # eğitilmiş YOLOv8s (en iyi tur)
├── 5_sayim_sistemi/
│   ├── sayim.py               # sistemin kalbi: tespit + takip + yeniden tanıma + sayım + yoğunluk
│   ├── arayuz.py              # Gradio web arayüzü
│   ├── takip_ayari.yaml       # ByteTrack ayarları
│   ├── degerlendir_*.py, yeniden_tanima_testi.py, elle_sayim_hazirla.py
│   ├── elle_sayim.csv         # elle sayım sonuçları
│   ├── ciktilar/              # ölçüm sonuçları
│   └── NASIL_CALISTIRILIR.txt
└── ara_dosyalar/              # veri setini hazırlama kodları
    ├── ham_kareler/kare_cikar.py, video_listesi.txt
    └── taslak_etiketler/on_etiketle.py
```

---

## 8. Kaynaklar

1. Redmon, J. vd. (2016). You Only Look Once: Unified, Real-Time Object Detection. CVPR.
2. Jocher, G., Chaurasia, A., Qiu, J. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics
3. Zhang, Y. vd. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV.
4. Wojke, N., Bewley, A., Paulus, D. (2017). Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT). ICIP.
5. Li, Y., Zhang, X., Chen, D. (2018). CSRNet: Dilated CNNs for Understanding Highly Congested Scenes. CVPR.
6. Lin, T.-Y. vd. (2014). Microsoft COCO: Common Objects in Context. ECCV.
7. Intel OpenVINO Toolkit · Gradio · Roboflow belgeleri. Videolar: Pexels (ücretsiz lisans).
