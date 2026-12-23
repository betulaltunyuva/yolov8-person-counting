"""Hazır YOLOv8 (COCO) modeliyle 'person' için TASLAK etiketler üretir.

Çıktı Roboflow'un okuduğu YOLOv8 klasör yapısındadır:
  <cikti>/train|valid|test/images/*.jpg
  <cikti>/train|valid|test/labels/*.txt   (sınıf x_merkez y_merkez genişlik yükseklik, 0-1 arası)
  <cikti>/data.yaml
Bölme VİDEO (sahne) bazındadır; aynı sahnenin kareleri tek bir bölümde kalır.
Bu etiketler yalnızca taslaktır; Roboflow'da elle kontrol edilip düzeltilmelidir.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

# Sahne bazlı bölme (dosya adının başına göre). Listede olmayan her şey train'e gider.
VALID = ("londra_seri_", "havalimani_gelis_", "guangzhou_")
TEST = ("yaz_yaya_gecidi_", "bugis_metro_", "istiklal_")

p = argparse.ArgumentParser()
p.add_argument("--kaynak", required=True)
p.add_argument("--cikti", required=True)
p.add_argument("--model", default="yolov8x.pt")
p.add_argument("--imgsz", type=int, default=960)
p.add_argument("--conf", type=float, default=0.35)
p.add_argument("--limit", type=int, default=0, help="test için ilk N görüntü")
args = p.parse_args()

src, out = Path(args.kaynak), Path(args.cikti)
images = sorted(src.glob("*.jpg"))
if args.limit:
    images = images[: args.limit]


def bolum(name: str) -> str:
    """Görüntünün hangi bölüme gideceği. Aynı videonun bütün kareleri aynı bölümde kalır;
    böylece model test videolarını eğitimde hiç görmez (benzer kareler ezberlenip sonuç şişmez)."""
    if name.startswith(VALID):
        return "valid"
    if name.startswith(TEST):
        return "test"
    return "train"


for s in ("train", "valid", "test"):
    (out / s / "images").mkdir(parents=True, exist_ok=True)
    (out / s / "labels").mkdir(parents=True, exist_ok=True)
(out / "data.yaml").write_text(
    "train: train/images\nval: valid/images\ntest: test/images\n\nnc: 1\nnames: ['person']\n",
    encoding="utf-8",
)

# Büyük ve hazır yolov8x modeli sadece TASLAK etiket için kullanıldı; asıl modelimiz (best.pt) bu verilerle eğitildi.
model = YOLO(args.model)
sayac = {"train": 0, "valid": 0, "test": 0}
kutu = 0
for i, img in enumerate(images, 1):
    s = bolum(img.name)
    r = model.predict(str(img), imgsz=args.imgsz, conf=args.conf, iou=0.6, # görüntüden nesne tespiti yapar
                      classes=[0], verbose=False)[0]
    # YOLO etiket biçimi: sınıf (0 = person) + kutunun merkez x, y, genişlik, yükseklik (resme oranla 0-1)
    satirlar = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                for x, y, w, h in r.boxes.xywhn.tolist()]
    (out / s / "labels" / f"{img.stem}.txt").write_text("\n".join(satirlar), encoding="utf-8")
    shutil.copy2(img, out / s / "images" / img.name)
    sayac[s] += 1
    kutu += len(satirlar)
    if i % 50 == 0 or i == len(images):
        print(f"{i}/{len(images)} görüntü, {kutu} kutu", flush=True)

print("Bölümler:", sayac, "| toplam kutu:", kutu)
