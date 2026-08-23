"""Hyperparametres partages par tout le projet.

Modele YOLO "v2-lite" : une seule echelle, grille S x S, B anchors par cellule,
C classes de scene routiere (voiture autonome). Changer de classes = editer
CLASSES ci-dessous ; tout le reste du code s'adapte via C = len(CLASSES).

Format d'une prediction par (cellule, anchor) : [tx, ty, tw, th, obj, cls_0..C-1]
soit 5 + C valeurs. Sortie du modele : (N, B*(5+C), S, S).
"""

import torch

# --- Image / grille ---
IMG_SIZE: int = 608  # cote de l'image carree en entree
S: int = 19           # cote de la grille (IMG_SIZE / 32)
B: int = 5            # nombre d'anchors par cellule

CLASSES: list[str] = [
    "biker",
    "car",
    "pedestrian",
    "trafficLight",
    "trafficLight-Green",
    "trafficLight-GreenLeft",
    "trafficLight-Red",
    "trafficLight-RedLeft",
    "trafficLight-Yellow",
    "trafficLight-YellowLeft",
    "truck"
]
C: int = len(CLASSES)

# --- Anchors (largeur, hauteur), en unites de cellule de grille ---
# Valeurs classiques type YOLOv2-VOC.
ANCHORS: torch.Tensor = torch.tensor([
    [1.19, 1.99],
    [2.79, 4.60],
    [4.54, 8.93],
    [8.06, 5.29],
    [10.33, 10.65],
])
assert ANCHORS.shape == (B, 2)

# --- Backbone ---
FREEZE_BACKBONE: bool = True  # gele resnet18 : seule la tete de detection apprend

# --- Entrainement ---
BATCH_SIZE: int = 16
LR: float = 1e-3
EPOCHS: int = 10
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# --- Post-traitement (inference) ---
SCORE_THRESHOLD: float = 0.3  # 0.5 masque trop de vraies detections (confiance sature lentement)
IOU_THRESHOLD: float = 0.5    # seuil IoU pour la NMS
MAX_BOXES: int = 20           # nb max de boites gardees apres NMS

# --- Poids des termes de la loss (voir yolo/loss.py) ---
LAMBDA_COORD: float = 5.0
LAMBDA_OBJ: float = 1.0
LAMBDA_NOOBJ: float = 0.5
LAMBDA_CLASS: float = 1.0
