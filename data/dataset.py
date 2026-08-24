"""Dataset PyTorch au format YOLO + encodage de la cible d'entrainement.

Un exemple = (image, cible, labels). L'image est un tenseur (3, IMG_SIZE,
IMG_SIZE) dans [0, 1]. La cible est un tenseur (S, S, B, 5+C) : pour chaque
cellule et chaque anchor, la reponse attendue du modele (inverse du decodage).
Les labels bruts sont renvoyes en plus : la cible peut perdre des boites, et
mesurer la mAP contre elle reviendrait a la mesurer contre une verite terrain
amputee.
"""

import glob
import os
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from config import Config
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
            values = line.split()
            if len(values) == 5:
                rows.append([float(v) for v in values])
    return torch.tensor(rows) if rows else torch.zeros((0, 5))


def build_targets(labels: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Construit la cible (S, S, B, 5+C) a partir des boites verite terrain.

    Chaque boite prend l'anchor de meilleure IoU largeur/hauteur dans sa cellule.
    Si cet anchor est deja pris, on se rabat sur le suivant par ordre d'IoU
    decroissante : la regle naive (jeter la boite) perdait 15,8 % de la verite
    terrain sur ce dataset, dont 29 % des pietons.
    """
    s, b = cfg.s, cfg.b
    target = torch.zeros((s, s, b, 5 + cfg.c))
    if labels.numel() == 0:
        return target

    cls = labels[:, 0].long()
    cx, cy, w, h = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]

    # cellule responsable, bornee a [0, S-1]
    col = (cx * s).long().clamp(0, s - 1)
    row = (cy * s).long().clamp(0, s - 1)

    # anchors du meilleur au pire, par IoU largeur/hauteur
    box_wh = torch.stack([w * s, h * s], dim=1)
    order = wh_iou(box_wh, cfg.anchors_tensor()).argsort(dim=1, descending=True)

    for k in range(labels.shape[0]):
        i, j = int(row[k]), int(col[k])
        for a in order[k].tolist():
            if target[i, j, a, 4] != 0:
                continue
            target[i, j, a, 0] = cx[k] * s - j  # offset dans la cellule
            target[i, j, a, 1] = cy[k] * s - i
            target[i, j, a, 2] = w[k] * s       # taille en unites de grille
            target[i, j, a, 3] = h[k] * s
            target[i, j, a, 4] = 1.0            # objet present
            target[i, j, a, 5 + int(cls[k])] = 1.0
            break

    return target


def augment_sample(
    image: Image.Image,
    labels: torch.Tensor,
    cfg: Config,
    rng: random.Random,
) -> tuple[Image.Image, torch.Tensor]:
    """Augmentation d'entrainement : flip horizontal + jitter couleur.

    Le flip est legitime sur ce dataset : aucune classe n'est chirale
    (GreenLeft / RedLeft designent la fleche affichee par le feu, pas une
    orientation dans l'image), donc cx -> 1 - cx suffit, sans remap de classe.
    Le jitter ne touche que les pixels : les boites sont renvoyees telles quelles.
    """
    if rng.random() < cfg.hflip:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        if labels.numel():
            labels = labels.clone()
            labels[:, 1] = 1.0 - labels[:, 1]

    if cfg.color_jitter > 0:
        amount = cfg.color_jitter
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            image = enhancer(image).enhance(rng.uniform(1 - amount, 1 + amount))

    return image, labels


def yolo_collate(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Empile images et cibles, garde les labels en liste (longueurs variables)."""
    images, targets, labels = zip(*batch)
    return torch.stack(images), torch.stack(targets), list(labels)


class YoloDataset(Dataset):
    """Lit data/dataset/images/<split> + labels/<split>."""

    def __init__(
        self,
        split: str,
        cfg: Config,
        root: str = ROOT,
        augment: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.augment = split == "train" if augment is None else augment
        self.img_paths = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
        self.lbl_dir = os.path.join(root, "labels", split)
        if not self.img_paths:
            raise FileNotFoundError(
                f"Aucune image dans {os.path.join(root, 'images', split)}. "
                f"Lance d'abord : python -m data.prepare_selfdriving "
                f'--src "data/Self Driving Car/export"'
            )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        name = os.path.splitext(os.path.basename(img_path))[0]

        size = self.cfg.img_size
        image = Image.open(img_path).convert("RGB").resize((size, size))
        labels = _load_labels(os.path.join(self.lbl_dir, name + ".txt"))

        if self.augment:
            # semee par (seed, idx) : reproductible, et deux workers ne tirent
            # pas la meme sequence
            image, labels = augment_sample(
                image, labels, self.cfg, random.Random((self.cfg.seed, idx).__hash__())
            )

        # np.array() copie -> tenseur inscriptible, evite le warning torch
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return tensor, build_targets(labels, self.cfg), labels
