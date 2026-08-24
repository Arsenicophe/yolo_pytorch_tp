"""k-means a distance IoU sur les boites du dataset -> anchors.

    python -m scripts.kmeans_anchors --src "data/Self Driving Car/export" --k 5

Les anchors YOLOv2-VOC livres avec le TP ne collent pas a ce dataset : 88 % des
boites tombent sur un seul anchor (avg IoU 0,356). Un k-means mesure descend a
0,606, soit le niveau du papier YOLOv2, et rend les 5 anchors reellement utiles.

Le script n'ecrit rien : il affiche les anchors, a recopier dans le YAML de
l'experience. Les anchors sont un hyperparametre, pas un artefact regenere en
silence a chaque run.

    --anchors "0.42,0.88 1.03,1.43 ..."   evalue un jeu existant sans clusteriser
"""

import argparse
import os

import numpy as np

from config import Config
from data.prepare_selfdriving import STEM_PATTERN, variant


def iou_wh(boxes: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """IoU largeur/hauteur (boites supposees centrees) : (n,2) x (k,2) -> (n,k)."""
    inter = (np.minimum(boxes[:, None, 0], anchors[None, :, 0])
             * np.minimum(boxes[:, None, 1], anchors[None, :, 1]))
    union = (boxes[:, 0:1] * boxes[:, 1:2]) + (anchors[:, 0] * anchors[:, 1]) - inter
    return inter / np.maximum(union, 1e-9)


def avg_iou(boxes: np.ndarray, anchors: np.ndarray) -> float:
    """IoU moyenne entre chaque boite et son meilleur anchor."""
    return float(iou_wh(boxes, anchors).max(axis=1).mean())


def kmeans_iou(
    boxes: np.ndarray, k: int, seed: int = 0, max_iter: int = 300
) -> tuple[np.ndarray, float]:
    """k-means avec la distance 1 - IoU, comme YOLOv2.

    La distance euclidienne favoriserait les grosses boites : c'est l'IoU qui
    mesure ce que le reseau doit reellement predire.
    """
    if k > len(boxes):
        raise ValueError(f"k={k} depasse le nombre de boites ({len(boxes)})")

    rng = np.random.default_rng(seed)
    centres = boxes[rng.choice(len(boxes), k, replace=False)].astype(float)

    for _ in range(max_iter):
        nearest = iou_wh(boxes, centres).argmax(axis=1)
        moved = np.array([
            boxes[nearest == i].mean(axis=0) if np.any(nearest == i) else centres[i]
            for i in range(k)
        ])
        if np.allclose(moved, centres):
            break
        centres = moved

    centres = centres[np.argsort(centres[:, 0] * centres[:, 1])]
    return centres, avg_iou(boxes, centres)


def load_boxes(src: str, s: int, keep: str = "precise") -> np.ndarray:
    """Lit les (w, h) de tous les labels d'une variante, en unites de cellule."""
    boxes = []
    for name in sorted(os.listdir(src)):
        stem, ext = os.path.splitext(name)
        if ext != ".txt":
            continue
        match = STEM_PATTERN.match(stem)
        if match is None or (keep != "all" and variant(match["hash"]) != keep):
            continue
        with open(os.path.join(src, name)) as f:
            for line in f:
                values = line.split()
                if len(values) == 5:
                    boxes.append((float(values[3]) * s, float(values[4]) * s))
    if not boxes:
        raise ValueError(f"aucune boite trouvee dans {src} pour la variante {keep!r}")
    return np.array(boxes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="dossier export/ de Roboflow")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--k", type=int, default=None, help="defaut : cfg.b")
    parser.add_argument("--s", type=int, default=None, help="defaut : cfg.s")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=("precise", "quantized", "all"),
                        default="precise")
    parser.add_argument("--anchors", default=None,
                        help='evalue un jeu existant, ex "0.42,0.88 1.03,1.43"')
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    k = args.k or cfg.b
    s = args.s or cfg.s

    boxes = load_boxes(args.src, s, args.variant)
    print(f"{len(boxes)} boites, grille S={s}")
    print(f"actuels (config)  avg IoU {avg_iou(boxes, np.array(cfg.anchors)):.3f}")

    if args.anchors:
        candidate = np.array([[float(v) for v in pair.split(",")]
                              for pair in args.anchors.split()])
        print(f"candidats         avg IoU {avg_iou(boxes, candidate):.3f}")
        return

    anchors, score = kmeans_iou(boxes, k, args.seed)
    print(f"k-means (k={k})    avg IoU {score:.3f}")
    print("\nA recopier dans le YAML :\n\nanchors:")
    for w, h in anchors:
        print(f"  - [{w:.2f}, {h:.2f}]")


if __name__ == "__main__":
    main()
