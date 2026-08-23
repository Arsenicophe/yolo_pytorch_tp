"""Prepare un dataset de detection MULTI-CLASSES au format YOLO dans data/dataset/.

Deux sources :
    --source synthetic : images synthetiques (une couleur/forme par classe) +
                         labels exacts. Hors-ligne, deterministe. Valide la
                         pipeline avant de brancher un vrai dataset.
    --source bdd       : BDD100K (Berkeley DeepDrive), telecharge via kagglehub.
                         Sous-ensemble stratifie proportionnel (voir make_from_bdd).

Les sources mappent leurs categories vers config.CLASSES (par nom) et ignorent
les objets/classes non gardes.

Format produit :
    data/dataset/images/{train,val}/*.jpg
    data/dataset/labels/{train,val}/*.txt   # "<classe> cx cy w h" normalises [0,1]
"""

import argparse
import glob
import json
import os
import random
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw

from config import CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")

Box = tuple[int, float, float, float, float]  # (classe, cx, cy, w, h) normalises


def _dirs() -> dict[str, tuple[str, str]]:
    paths = {}
    for split in ("train", "val"):
        img_dir = os.path.join(ROOT, "images", split)
        lbl_dir = os.path.join(ROOT, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        paths[split] = (img_dir, lbl_dir)
    return paths


def _write_label(lbl_path: str, boxes: list[Box]) -> None:
    with open(lbl_path, "w") as f:
        for cls, cx, cy, w, h in boxes:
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


def make_synthetic(n_total: int = 400, size: int = 416, seed: int = 0) -> None:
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

        boxes: list[Box] = []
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
# Source 2 : BDD100K (Berkeley DeepDrive) telecharge via Kaggle
# --------------------------------------------------------------------------- #
# Categories des labels detection BDD100K -> nos CLASSES. 'rider' compte comme
# 'person' ; 'traffic sign' est ignore (impossible d'isoler les stop signs) ;
# on accepte les deux nomenclatures (2018 : bike/motor, 2020 : bicycle/...).
BDD_TO_OURS = {
    "person": "person", "pedestrian": "person", "rider": "person",
    "car": "car", "bus": "bus", "truck": "truck",
    "bike": "bicycle", "bicycle": "bicycle",
    "motor": "motorcycle", "motorcycle": "motorcycle",
    "traffic light": "traffic_light",
}


def _find_one(bdd_dir: str, pattern: str, what: str) -> str:
    hits = glob.glob(os.path.join(bdd_dir, "**", pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{what} introuvable ({pattern}) sous {bdd_dir}")
    return hits[0]


def _class_pct(items: list[tuple[str, list[Box]]]) -> list[float]:
    """% d'instances par classe sur une liste de (chemin_image, boites)."""
    counts = [0] * len(CLASSES)
    for _, boxes in items:
        for cls, *_ in boxes:
            counts[cls] += 1
    total = max(sum(counts), 1)
    return [100.0 * v / total for v in counts]


def make_from_bdd(
    bdd_dir: str,
    max_train: int = 8000,
    max_val: int = 2000,
    size: int = 416,
    workers: int = 8,
    seed: int = 0,
) -> None:
    """Convertit un sous-ensemble STRATIFIE de BDD100K vers notre format YOLO.

    Attend sous `bdd_dir` (recherche recursive) :
        bdd100k_labels_images_train.json / bdd100k_labels_images_val.json
        images/100k/train/*.jpg          / images/100k/val/*.jpg

    Echantillonnage stratifie PROPORTIONNEL : les images sont groupees par
    combinaison de classes presentes, et chaque groupe contribue au subset au
    prorata de sa taille -> la distribution des classes du subset reflete celle
    du set complet, sans biais d'ordre du JSON (sequences video voisines).
    Tirage deterministe via `seed`. data/dataset/ est purge avant conversion.
    """
    shutil.rmtree(ROOT, ignore_errors=True)  # garantit un dataset 100 % BDD
    paths = _dirs()
    rng = random.Random(seed)

    def resize_save(src_path: str, out_path: str) -> None:
        Image.open(src_path).convert("RGB").resize((size, size)).save(out_path, quality=90)

    for split, quota in (("train", max_train), ("val", max_val)):
        lbl_json = _find_one(bdd_dir, f"bdd100k_labels_images_{split}.json", f"labels {split}")
        img_root = os.path.dirname(_find_one(bdd_dir, os.path.join("images", "100k", split, "*.jpg"),
                                             f"images {split}"))
        img_dir, lbl_dir = paths[split]

        with open(lbl_json) as f:
            entries = json.load(f)

        # --- Passe 1 : indexer les images utiles (boites normalisees) ---
        usable: list[tuple[str, list[Box]]] = []
        for entry in entries:
            src = os.path.join(img_root, entry["name"])
            if not os.path.exists(src):
                continue  # image absente (ex. archive partielle)
            with Image.open(src) as im:
                W, H = im.size  # lecture d'en-tete seulement, pas de decode
            boxes: list[Box] = []
            for obj in entry.get("labels", []):
                our_name = BDD_TO_OURS.get(obj.get("category"))
                if our_name is None or "box2d" not in obj:
                    continue  # classe non gardee ou annotation non-boite (lane...)
                b = obj["box2d"]
                boxes.append((CLASSES.index(our_name),
                              (b["x1"] + b["x2"]) / 2 / W, (b["y1"] + b["y2"]) / 2 / H,
                              (b["x2"] - b["x1"]) / W, (b["y2"] - b["y1"]) / H))
            if boxes:
                usable.append((src, boxes))

        # --- Echantillonnage stratifie proportionnel ---
        if len(usable) <= quota:
            sample = list(usable)
        else:
            strata: dict[frozenset, list[tuple[str, list[Box]]]] = {}
            for item in usable:
                key = frozenset(cls for cls, *_ in item[1])
                strata.setdefault(key, []).append(item)
            sample = []
            for group in strata.values():
                k = round(len(group) * quota / len(usable))
                sample.extend(rng.sample(group, min(k, len(group))))
            if len(sample) > quota:  # corrige les arrondis
                sample = rng.sample(sample, quota)
            elif len(sample) < quota:
                chosen = {src for src, _ in sample}
                rest = [it for it in usable if it[0] not in chosen]
                sample.extend(rng.sample(rest, quota - len(sample)))
        rng.shuffle(sample)

        print(f"[bdd] {split}: {len(sample)}/{len(usable)} images "
              f"(distribution instances complet -> subset)")
        for name, full, sub in zip(CLASSES, _class_pct(usable), _class_pct(sample)):
            if full or sub:
                print(f"    {name:14s} {full:5.1f}% -> {sub:5.1f}%")

        # --- Passe 2 : conversion (redimensionnement parallele) ---
        pending = deque()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for kept, (src, boxes) in enumerate(sample):
                pending.append(pool.submit(resize_save, src, os.path.join(img_dir, f"{kept:06d}.jpg")))
                _write_label(os.path.join(lbl_dir, f"{kept:06d}.txt"), boxes)
                while len(pending) > workers * 4:
                    pending.popleft().result()
            while pending:
                pending.popleft().result()
        print(f"[bdd] split '{split}' : {len(sample)} images gardees")
    print(f"[bdd] {len(CLASSES)} classes -> {ROOT}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["synthetic", "bdd"], default="synthetic")
    p.add_argument("--n", type=int, default=400, help="nb d'images (synthetic)")
    p.add_argument("--max-train", type=int, default=8000, help="cap train (bdd)")
    p.add_argument("--max-val", type=int, default=2000, help="cap val (bdd)")
    p.add_argument("--workers", type=int, default=8, help="threads decode/save (bdd)")
    p.add_argument("--bdd-dir", default=None,
                   help="dossier BDD100K telecharge via kagglehub (source bdd)")
    p.add_argument("--seed", type=int, default=0,
                   help="graine de l'echantillonnage stratifie (bdd)")
    args = p.parse_args()

    if args.source == "synthetic":
        make_synthetic(n_total=args.n)
    else:
        if not args.bdd_dir:
            p.error("--source bdd exige --bdd-dir (dossier renvoye par kagglehub)")
        make_from_bdd(args.bdd_dir, max_train=args.max_train, max_val=args.max_val,
                      workers=args.workers, seed=args.seed)


if __name__ == "__main__":
    main()
