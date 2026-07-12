"""Prepare un dataset de detection MULTI-CLASSES au format YOLO dans data/dataset/.

Trois sources (fourni, rien a completer ici) :
  --source synthetic : images synthetiques (une couleur/forme par classe) + labels exacts.
                       Hors-ligne, deterministe. Valide la pipeline.
  --source coco      : COCO 2017 (detection-datasets/coco) STREAME depuis Hugging Face.
                       On filtre aux classes de config.CLASSES et on s'arrete apres
                       MAX_TRAIN / MAX_VAL images -> gros dataset sans tout telecharger.
                       C'est le choix pour de bons resultats.
  --source hf        : Francesco/road-traffic (~800 images), petit et rapide.

Toutes les sources mappent leurs categories vers config.CLASSES (par NOM) et ignorent
les objets/classes non gardes.

Format produit :
  data/dataset/images/{train,val}/*.jpg
  data/dataset/labels/{train,val}/*.txt   # lignes "<classe> cx cy w h" normalisees [0,1]
"""

import argparse
import os
import random

from PIL import Image, ImageDraw

from config import CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")


def _dirs():
    paths = {}
    for split in ("train", "val"):
        img_dir = os.path.join(ROOT, "images", split)
        lbl_dir = os.path.join(ROOT, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        paths[split] = (img_dir, lbl_dir)
    return paths


def _write_label(lbl_path, boxes):
    """boxes : liste de (classe:int, cx, cy, w, h) normalises."""
    with open(lbl_path, "w") as f:
        for (cls, cx, cy, w, h) in boxes:
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


# --------------------------------------------------------------------------- #
# Source 1 : dataset synthetique multi-classes
# --------------------------------------------------------------------------- #
# Une "apparence" par classe : couleur + gammes de taille (en pixels).
CLASS_STYLE = {
    "person":        {"color": (210, 120, 180), "w": (16, 30),  "h": (46, 82)},
    "bicycle":       {"color": (40, 180, 70),   "w": (24, 48),  "h": (30, 55)},
    "car":           {"color": (60, 90, 200),   "w": (70, 122), "h": (30, 52)},
    "motorcycle":    {"color": (200, 40, 40),   "w": (30, 55),  "h": (28, 50)},
    "bus":           {"color": (230, 140, 30),  "w": (110, 175), "h": (45, 78)},
    "truck":         {"color": (120, 80, 40),   "w": (90, 150), "h": (45, 80)},
    "traffic_light": {"color": (240, 220, 40),  "w": (14, 22),  "h": (34, 54)},
    "stop_sign":     {"color": (220, 30, 30),   "w": (24, 40),  "h": (24, 40)},
}


def make_synthetic(n_total=400, size=416, seed=0):
    random.seed(seed)
    paths = _dirs()
    n_val = max(1, n_total // 5)
    usable = [c for c in CLASSES if c in CLASS_STYLE]  # s'adapte si CLASSES change

    for k in range(n_total):
        split = "val" if k < n_val else "train"
        img_dir, lbl_dir = paths[split]

        img = Image.new("RGB", (size, size), (110, 110, 115))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, size, int(size * 0.35)], fill=(150, 180, 210))  # ciel

        boxes = []
        for _ in range(random.randint(1, 5)):
            name = random.choice(usable)
            st = CLASS_STYLE[name]
            w = random.randint(*st["w"])
            h = random.randint(*st["h"])
            x1 = random.randint(0, size - w)
            top = int(size * 0.05) if name == "traffic_light" else int(size * 0.32)
            y1 = random.randint(top, size - h)
            d.rectangle([x1, y1, x1 + w, y1 + h], fill=st["color"], outline=(0, 0, 0))

            cls = CLASSES.index(name)
            cx = (x1 + w / 2) / size
            cy = (y1 + h / 2) / size
            boxes.append((cls, cx, cy, w / size, h / size))

        img.save(os.path.join(img_dir, f"{k:05d}.jpg"), quality=90)
        _write_label(os.path.join(lbl_dir, f"{k:05d}.txt"), boxes)

    print(f"[synthetic] {n_total} images ({len(usable)} classes) -> {ROOT}")


# --------------------------------------------------------------------------- #
# Source 2 : COCO 2017 streame, filtre aux classes de conduite
# --------------------------------------------------------------------------- #
# Les 80 noms de classes COCO, dans l'ordre contigu (0..79) de detection-datasets/coco.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]
# nom COCO -> nom dans config.CLASSES (les espaces deviennent des underscores).
COCO_TO_OURS = {name: name.replace(" ", "_") for name in COCO_NAMES}


def make_from_coco(max_train=15000, max_val=3000, size=416,
                   repo="detection-datasets/coco", workers=8):
    import io
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from datasets import load_dataset
    from datasets import Image as HFImage

    paths = _dirs()

    def our_id(coco_cat):
        our_name = COCO_TO_OURS.get(COCO_NAMES[coco_cat])
        return CLASSES.index(our_name) if our_name in CLASSES else None

    def decode_resize_save(raw, out_path):
        img = Image.open(io.BytesIO(raw["bytes"])) if raw["bytes"] else Image.open(raw["path"])
        img.convert("RGB").resize((size, size)).save(out_path, quality=90)

    for split, hf_split, cap in (("train", "train", max_train), ("val", "val", max_val)):
        img_dir, lbl_dir = paths[split]
        ds = load_dataset(repo, split=hf_split, streaming=True)  # lazy, pas de gros DL
        # decode=False : on recoit les octets JPEG bruts, le decodage (couteux)
        # part dans le pool de threads au lieu de bloquer le flux.
        ds = ds.cast_column("image", HFImage(decode=False))
        kept = 0
        pending = deque()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for ex in ds:
                W, H = ex["width"], ex["height"]
                boxes = []
                for (x1, y1, x2, y2), cat in zip(ex["objects"]["bbox"], ex["objects"]["category"]):
                    cls = our_id(cat)
                    if cls is None:
                        continue  # classe non gardee
                    cx = ((x1 + x2) / 2) / W
                    cy = ((y1 + y2) / 2) / H
                    boxes.append((cls, cx, cy, (x2 - x1) / W, (y2 - y1) / H))
                if not boxes:
                    continue  # aucune classe utile dans cette image -> on saute
                pending.append(pool.submit(decode_resize_save, ex["image"],
                                           os.path.join(img_dir, f"{kept:06d}.jpg")))
                _write_label(os.path.join(lbl_dir, f"{kept:06d}.txt"), boxes)
                kept += 1
                while len(pending) > workers * 4:  # borne la memoire (octets en attente)
                    pending.popleft().result()
                if kept % 1000 == 0:
                    print(f"[coco] {split}: {kept}/{cap}")
                if kept >= cap:
                    break
            while pending:
                pending.popleft().result()
        print(f"[coco] split '{split}' : {kept} images gardees")
    print(f"[coco] {len(CLASSES)} classes -> {ROOT}")


# --------------------------------------------------------------------------- #
# Source 3 : Francesco/road-traffic (petit, rapide)
# --------------------------------------------------------------------------- #
HF_TO_OURS = {
    "bicycles": "bicycle", "buses": "bus", "motorcycles": "motorcycle",
    "traffic lights": "traffic_light", "vehicles": "car",
    # 'crosswalks', 'fire hydrants' -> non presents dans CLASSES par defaut, ignores
}


def make_from_hf(repo="Francesco/road-traffic", size=416):
    from datasets import load_dataset

    paths = _dirs()
    ds = load_dataset(repo)
    hf_names = ds["train"].features["objects"].feature["category"].names

    def our_id(hf_cat):
        our_name = HF_TO_OURS.get(hf_names[hf_cat])
        return CLASSES.index(our_name) if our_name in CLASSES else None

    for hf_split, split in (("train", "train"), ("validation", "val")):
        if hf_split not in ds:
            continue
        img_dir, lbl_dir = paths[split]
        for k, ex in enumerate(ds[hf_split]):
            img = ex["image"].convert("RGB")
            W, H = img.width, img.height
            img.resize((size, size)).save(os.path.join(img_dir, f"{k:05d}.jpg"), quality=90)
            boxes = []
            for (bx, by, bw, bh), cat in zip(ex["objects"]["bbox"], ex["objects"]["category"]):
                cls = our_id(cat)
                if cls is None:
                    continue
                boxes.append((cls, (bx + bw / 2) / W, (by + bh / 2) / H, bw / W, bh / H))
            _write_label(os.path.join(lbl_dir, f"{k:05d}.txt"), boxes)
        print(f"[hf] split '{split}' : {len(ds[hf_split])} images")
    print(f"[hf] -> {ROOT}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["synthetic", "coco", "hf"], default="synthetic")
    p.add_argument("--n", type=int, default=400, help="nb d'images (synthetic)")
    p.add_argument("--max-train", type=int, default=15000, help="cap train (coco)")
    p.add_argument("--max-val", type=int, default=3000, help="cap val (coco)")
    p.add_argument("--workers", type=int, default=8, help="threads decode/save (coco)")
    args = p.parse_args()

    if args.source == "synthetic":
        make_synthetic(n_total=args.n)
    elif args.source == "coco":
        make_from_coco(max_train=args.max_train, max_val=args.max_val, workers=args.workers)
    else:
        make_from_hf()


if __name__ == "__main__":
    main()
