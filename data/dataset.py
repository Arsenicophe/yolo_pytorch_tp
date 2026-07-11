"""Dataset PyTorch au format YOLO + encodage de la cible d'entrainement.

Un exemple = (image, cible). L'image est un tenseur (3, IMG_SIZE, IMG_SIZE) dans [0,1].
La cible est un tenseur (S, S, B, 5+C) : pour chaque cellule et chaque anchor, on stocke
la "reponse attendue" du modele. C'est l'inverse du decodage.
"""

import os
import glob

import torch
from PIL import Image
from torch.utils.data import Dataset

from config import IMG_SIZE, S, B, C, ANCHORS
from yolo.boxes import wh_iou

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")


def _load_labels(path):
    """Lit un fichier .txt YOLO -> tenseur (n, 5) : (classe, cx, cy, w, h)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return torch.zeros((0, 5))
    rows = []
    with open(path) as f:
        for line in f:
            vals = line.split()
            if len(vals) == 5:
                rows.append([float(v) for v in vals])
    return torch.tensor(rows) if rows else torch.zeros((0, 5))


def build_targets(labels):
    """Construit la cible (S, S, B, 5+C) à partir des boîtes vérité terrain."""

    target = torch.zeros((S, S, B, 5 + C))
    anchors = ANCHORS  # (B,2) en unités de grille

    for label in labels:
        cls = int(label[0])
        cx, cy, w, h = label[1], label[2], label[3], label[4]

        # -------------------------------------------------
        # 1) Cellule responsable
        # -------------------------------------------------
        j = int(cx * S)
        i = int(cy * S)

        # Sécurité : rester dans [0,S-1]
        j = min(max(j, 0), S - 1)
        i = min(max(i, 0), S - 1)

        # -------------------------------------------------
        # 2) Anchor responsable
        # -------------------------------------------------
        box_wh = torch.tensor([[w * S, h * S]])  # (1,2)

        ious = wh_iou(box_wh, anchors)           # (1,B)

        a = torch.argmax(ious, dim=1).item()

        # -------------------------------------------------
        # 3) Remplissage de la cible
        # -------------------------------------------------
        if target[i, j, a, 4] == 0:

            # offset dans la cellule
            tx = cx * S - j
            ty = cy * S - i

            # taille en unités grille
            tw = w * S
            th = h * S

            target[i, j, a, 0] = tx
            target[i, j, a, 1] = ty
            target[i, j, a, 2] = tw
            target[i, j, a, 3] = th

            # objet présent
            target[i, j, a, 4] = 1.0

            # one-hot classe
            target[i, j, a, 5 + cls] = 1.0

    return target


class YoloDataset(Dataset):
    """Lit data/dataset/images/<split> + labels/<split> et renvoie (image, cible)."""

    def __init__(self, split="train", root=ROOT, img_size=IMG_SIZE):
        self.img_size = img_size
        self.img_paths = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
        self.lbl_dir = os.path.join(root, "labels", split)
        if not self.img_paths:
            raise FileNotFoundError(
                f"Aucune image dans {os.path.join(root, 'images', split)}. "
                f"Lance d'abord : python -m data.download_data --source synthetic"
            )

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        name = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(self.lbl_dir, name + ".txt")

        img = Image.open(img_path).convert("RGB").resize((self.img_size, self.img_size))
        img = torch.from_numpy(_to_array(img)).permute(2, 0, 1).float() / 255.0

        labels = _load_labels(lbl_path)
        target = build_targets(labels)
        return img, target


def _to_array(pil_img):
    import numpy as np
    return np.array(pil_img)  # copie -> tenseur inscriptible (pas de warning torch)
