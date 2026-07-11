"""Fonction de perte YOLO.

On compare la sortie brute du modele a la cible construite par build_targets.
Tout se passe dans "l'espace grille" (largeurs/hauteurs en unites de cellule), le
meme que celui de la cible. 4 termes :
    - coord   : localisation (centre + taille), uniquement la ou il y a un objet
    - obj     : la confiance doit valoir 1 la ou il y a un objet
    - noobj   : la confiance doit valoir 0 ailleurs (tres nombreuses cases -> ponderee)
    - class   : bonne classe la ou il y a un objet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (S, B, C, ANCHORS,
                    LAMBDA_COORD, LAMBDA_OBJ, LAMBDA_NOOBJ, LAMBDA_CLASS)
from yolo.decode import reshape_output


class YoloLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        """pred : (N, B*(5+C), S, S) brut.  target : (N, S, S, B, 5+C)."""
        pred = reshape_output(pred)                 # (N, S, S, B, 5+C)
        anchors = ANCHORS.to(pred.device).view(1, 1, 1, B, 2)

        obj = target[..., 4] == 1                   # (N, S, S, B) bool : objet present
        noobj = ~obj

        # --- Predictions decodees dans l'espace grille ---
        # pred_xy : offset predit dans la cellule, dans [0, 1]
        pred_xy = torch.sigmoid(pred[..., 0:2])
        # pred_wh : taille predite en unites de grille (comme la cible)
        pred_wh = anchors * torch.exp(pred[..., 2:4])
        pred_obj = torch.sigmoid(pred[..., 4])      # (N, S, S, B)
        pred_cls = torch.sigmoid(pred[..., 5:])     # (N, S, S, B, C)

        N = pred.shape[0]

        # TODO(1) coord_loss (seulement sur les cases 'obj') :
        coord_loss = (
        F.mse_loss(
            pred_xy[obj],
            target[..., 0:2][obj],
            reduction="sum"
        )
        + F.mse_loss(
            torch.sqrt(pred_wh.clamp(min=1e-6)[obj]),
            torch.sqrt(target[..., 2:4].clamp(min=1e-6)[obj]),
            reduction="sum"
        )
        ) * LAMBDA_COORD

        obj_loss = F.mse_loss(
            pred_obj[obj],
            torch.ones_like(pred_obj[obj]),
            reduction="sum"
        ) * LAMBDA_OBJ

        noobj_loss = F.mse_loss(
            pred_obj[noobj],
            torch.zeros_like(pred_obj[noobj]),
            reduction="sum"
        ) * LAMBDA_NOOBJ

        class_loss = F.mse_loss(
            pred_cls[obj],
            target[..., 5:][obj],
            reduction="sum"
        ) * LAMBDA_CLASS

        return (coord_loss + obj_loss + noobj_loss + class_loss) / N