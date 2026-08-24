"""Fonction de perte YOLO.

Compare la sortie brute du modele a la cible produite par build_targets, dans
"l'espace grille" (tailles en unites de cellule). Quatre termes :
    - coord : MSE sur le centre (apres sigmoid) et sqrt(w, h), cellules avec objet
    - obj   : BCE -> confiance 1 sur l'anchor responsable
    - noobj : BCE -> confiance 0 partout ailleurs (ponderee, tres nombreuses cases)
    - class : CrossEntropy (classes mutuellement exclusives), cellules avec objet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ANCHORS, B, LAMBDA_CLASS, LAMBDA_COORD, LAMBDA_NOOBJ, LAMBDA_OBJ, Config
from yolo.decode import reshape_output


class YoloLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred : (N, B*(5+C), S, S) brut. target : (N, S, S, B, 5+C)."""
        # Config() temporaire : tache 9 fera passer cfg en parametre de YoloLoss.
        pred = reshape_output(pred, Config())  # (N, S, S, B, 5+C)
        anchors = ANCHORS.to(pred.device).view(1, 1, 1, B, 2)
        N = pred.shape[0]

        obj = target[..., 4] == 1  # (N, S, S, B) : objet present
        noobj = ~obj

        pred_xy = torch.sigmoid(pred[..., 0:2])
        pred_wh = anchors * torch.exp(pred[..., 2:4])
        obj_logit = pred[..., 4]
        cls_logits = pred[..., 5:]

        # sqrt sur w/h : equilibre l'erreur entre petites et grosses boites
        coord_loss = (
            F.mse_loss(pred_xy[obj], target[..., 0:2][obj], reduction="sum")
            + F.mse_loss(torch.sqrt(pred_wh[obj].clamp(min=1e-6)),
                        torch.sqrt(target[..., 2:4][obj].clamp(min=1e-6)),
                        reduction="sum")
        ) * LAMBDA_COORD

        obj_loss = F.binary_cross_entropy_with_logits(
            obj_logit[obj], torch.ones_like(obj_logit[obj]), reduction="sum"
        ) * LAMBDA_OBJ
        noobj_loss = F.binary_cross_entropy_with_logits(
            obj_logit[noobj], torch.zeros_like(obj_logit[noobj]), reduction="sum"
        ) * LAMBDA_NOOBJ

        class_target = target[..., 5:][obj].argmax(dim=-1)
        class_loss = F.cross_entropy(cls_logits[obj], class_target, reduction="sum") * LAMBDA_CLASS

        return (coord_loss + obj_loss + noobj_loss + class_loss) / N
