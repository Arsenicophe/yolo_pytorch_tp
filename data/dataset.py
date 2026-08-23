"""Dataset PyTorch au format YOLO + encodage de la cible d'entrainement.

Un exemple = (image, cible). L'image est un tenseur (3, IMG_SIZE, IMG_SIZE) dans
[0, 1]. La cible est un tenseur (S, S, B, 5+C) : pour chaque cellule et chaque
anchor, la reponse attendue du modele (inverse du decodage).
"""

import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import ANCHORS, B, C, IMG_SIZE, S
from yolo.boxes import wh_iou

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")


def _load_labels(path: str) -> torch.Tensor:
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


def build_targets(labels: torch.Tensor) -> torch.Tensor:
    """Construit la cible (S, S, B, 5+C) a partir des boites verite terrain."""
    target = torch.zeros((S, S, B, 5 + C))

    for label in labels:
        cls = int(label[0])
        cx, cy, w, h = label[1], label[2], label[3], label[4]

        # cellule responsable, bornee a [0, S-1]
        j = min(max(int(cx * S), 0), S - 1)
        i = min(max(int(cy * S), 0), S - 1)

        # anchor responsable : meilleure IoU largeur/hauteur
        box_wh = torch.tensor([[w * S, h * S]])
        a = torch.argmax(wh_iou(box_wh, ANCHORS), dim=1).item()

        if target[i, j, a, 4] == 0:  # premiere boite assignee a cette cellule/anchor
            target[i, j, a, 0] = cx * S - j  # offset dans la cellule
            target[i, j, a, 1] = cy * S - i
            target[i, j, a, 2] = w * S       # taille en unites de grille
            target[i, j, a, 3] = h * S
            target[i, j, a, 4] = 1.0         # objet present
            target[i, j, a, 5] = cls   # on va utiliser la cross entropie

    return target


class YoloDataset(Dataset):
    """Lit data/dataset/images/<split> + labels/<split> et renvoie (image, cible)."""

    def __init__(self, split: str = "train", root: str = ROOT, img_size: int = IMG_SIZE) -> None:
        self.img_size = img_size
        self.img_paths = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
        self.lbl_dir = os.path.join(root, "labels", split)
        if not self.img_paths:
            raise FileNotFoundError(
                f"Aucune image dans {os.path.join(root, 'images', split)}. "
                f"Lance d'abord : python -m data.download_data --source synthetic"
            )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        name = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(self.lbl_dir, name + ".txt")

        img = Image.open(img_path).convert("RGB").resize((self.img_size, self.img_size))
        # np.array() copie -> tenseur inscriptible, evite le warning torch
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        target = build_targets(_load_labels(lbl_path))
        return img_tensor, target
