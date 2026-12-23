"""Videolardan belirli aralıklarla kare çıkarır.

Kullanım:  python kare_cikar.py            (varsayılan: 0.5 sn'de bir kare)
           python kare_cikar.py --aralik 1.0
Çıktı adları video adıyla başlar (örn. auckland_2_00012.jpg); böylece
train/val/test ayrımı video (sahne) bazında kolayca yapılabilir.
"""
import argparse  # terminalden parametre alır
from pathlib import Path  # dosya ve klasör dosyalarını yönetir

import cv2 # videoları okur ve görüntüleri kaydeder

p = argparse.ArgumentParser()
p.add_argument("--videolar", default="videolar")
p.add_argument("--cikti", default="kareler")
p.add_argument("--aralik", type=float, default=0.5, help="kaç saniyede bir kare")
args = p.parse_args()

video_dir, out_dir = Path(args.videolar), Path(args.cikti)
out_dir.mkdir(exist_ok=True)

toplam = 0
for video in sorted(video_dir.glob("*.mp4")):  # videoları tek tek dolaşır
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    sonraki_t = 0.0             # bir sonraki kaydedilecek zaman (sn)
    i = kaydedilen = 0
    while True:                 # bir videonun içindeki kareleri tek tek dolaşır
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps                       # bu karenin videodaki zamanı (saniye)
        if t + 1e-6 >= sonraki_t:         # zamanı geldiyse kaydet (fps ne olursa olsun 0,5 sn'de bir)
            cv2.imwrite(str(out_dir / f"{video.stem}_{kaydedilen:05d}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            kaydedilen += 1
            sonraki_t += args.aralik
        i += 1
    cap.release()
    toplam += kaydedilen
    # Kare adındaki sıra numarası × 0,5 = videodaki saniye (değerlendirmede bu ilişki kullanılıyor)
    print(f"{video.name:28s} {i / fps:5.1f} sn  ->  {kaydedilen} kare")

print(f"\nToplam: {toplam} kare  ({out_dir}/)")
