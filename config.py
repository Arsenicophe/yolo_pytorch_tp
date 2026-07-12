"""Hyperparametres partages par tout le projet.

Modele YOLO "v2-lite" : une seule echelle, grille S x S, B anchors par cellule,
C classes. On detecte plusieurs categories de scene routiere (voiture autonome).
Pour changer de classes : edite simplement la liste CLASSES ci-dessous ; tout le
reste du code s'adapte via C = len(CLASSES). Le telechargement du dataset reel
(data/download_data.py) filtre/mappe automatiquement les classes gardees.

Format d'une prediction par (cellule, anchor) : [tx, ty, tw, th, obj, cls_0..C-1]
soit 5 + C valeurs. Sortie du modele : (N, B*(5+C), S, S).
"""

import torch

# --- Image / grille ---
IMG_SIZE = 416          # cote de l'image carree en entree
S = 13                  # cote de la grille (IMG_SIZE / 32)
B = 5                   # nombre d'anchors par cellule
CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic_light",
    "stop_sign",
]
C = len(CLASSES)        # nombre de classes

# --- Anchors (en unites de cellule de grille, pour une grille 13x13) ---
# (largeur, hauteur). Valeurs classiques type YOLOv2-VOC.
ANCHORS = torch.tensor([
    [1.19, 1.99],
    [2.79, 4.60],
    [4.54, 8.93],
    [8.06, 5.29],
    [10.33, 10.65],
])
assert ANCHORS.shape == (B, 2)

# --- Backbone (extracteur de features) ---
# "pretrained" : resnet18 pre-entraine ImageNet (transfer learning) -> meilleurs
#                resultats, convergence rapide. Recommande.
# "scratch"    : notre petit CNN entraine de zero (model/backbone.py, a completer).
BACKBONE = "pretrained"
FREEZE_BACKBONE = True   # geler les poids pre-entraines (transfer learning classique)

# --- Entrainement ---
BATCH_SIZE = 16
LR = 1e-3
EPOCHS = 40
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Post-traitement (inference) ---
SCORE_THRESHOLD = 0.3   # seuil sur (obj * proba classe) — 0.5 masque trop de vraies
                        # detections avec ce mini-modele entraine en MSE
IOU_THRESHOLD = 0.5     # seuil IoU pour la NMS
MAX_BOXES = 20          # nb max de boites gardees apres NMS

# --- Poids des termes de la loss (voir yolo/loss.py) ---
LAMBDA_COORD = 5.0
LAMBDA_OBJ = 1.0
LAMBDA_NOOBJ = 0.5
LAMBDA_CLASS = 1.0
