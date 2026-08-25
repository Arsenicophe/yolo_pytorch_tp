"""Utilitaires de rendu : conversion PIL <-> tenseur, dessin des boites detectees.

Aucune logique specifique a l'inference ici (juste du rendu) : partage entre
`infer.py` (CLI) et `engine/train.py` (onglet IMAGES de TensorBoard), pour que
ni l'un ni l'autre n'ait a importer le script CLI de l'autre.
"""

import colorsys

import numpy as np
import torch
from PIL import Image, ImageDraw

from config import Config


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL image -> tenseur (3, H, W) normalise dans [0, 1].

    np.array() copie -> tenseur inscriptible, evite le warning torch "The
    given NumPy array is not writable" que declenche np.asarray() (la vue
    qu'il renvoie partage le buffer, non modifiable, du tableau PIL sous-jacent).
    """
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0


def _class_color(idx: int) -> tuple[int, int, int]:
    """Couleur distincte et deterministe par indice de classe (teinte espacee)."""
    r, g, b = colorsys.hsv_to_rgb((idx * 0.618) % 1.0, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw(
    pil: Image.Image,
    scores: torch.Tensor,
    boxes: torch.Tensor,
    classes: torch.Tensor,
    cfg: Config,
) -> Image.Image:
    """Dessine les boites et etiquettes sur l'image (in-place, renvoyee pour chainage)."""
    drawer = ImageDraw.Draw(pil)
    for score, box, cls in zip(scores, boxes, classes):
        x1, y1, x2, y2 = (float(v) for v in box)
        color = _class_color(int(cls))
        drawer.rectangle([x1, y1, x2, y2], outline=color, width=3)
        drawer.text((x1 + 2, max(0.0, y1 - 12)),
                    f"{cfg.classes[int(cls)]} {float(score):.2f}", fill=color)
    return pil
