"""Fonction de perte YOLO.

Compare la sortie brute du modele a la cible produite par build_targets, dans
"l'espace grille" (tailles en unites de cellule). Quatre termes :
    - coord : MSE sur le centre (apres sigmoid) et sqrt(w, h), cellules avec objet
    - obj   : BCE -> confiance = IoU(boite predite, boite vraie), anchor responsable
    - noobj : BCE -> confiance 0 partout ailleurs, sauf les anchors "a ignorer"
    - class : CrossEntropy (classes mutuellement exclusives), cellules avec objet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from yolo.boxes import box_iou, box_iou_pairwise, xywh_to_corners
from yolo.decode import cell_offsets, reshape_output


class YoloLoss(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """pred : (N, B*(5+C), S, S) brut, ou deja (N, S, S, B, 5+C).
        target : (N, S, S, B, 5+C).

        Retourne (total differentiable, termes detaches pour le logging).
        """
        cfg = self.cfg
        if pred.dim() == 4:
            pred = reshape_output(pred, cfg)
        n = pred.shape[0]

        anchors = cfg.anchors_tensor(pred.device).view(1, 1, 1, cfg.b, 2)
        offsets = cell_offsets(cfg, pred.device)

        obj = target[..., 4] == 1

        pred_xy = torch.sigmoid(pred[..., 0:2])
        # clamp : exp() sature en inf des tw ~ 90, ce qui empoisonne toute la loss
        pred_wh = anchors * torch.exp(pred[..., 2:4].clamp(max=20.0))
        obj_logit = pred[..., 4]
        cls_logits = pred[..., 5:]

        # coordonnees absolues en unites de grille, pour les IoU
        pred_boxes = torch.cat([pred_xy + offsets, pred_wh], dim=-1)
        true_boxes = torch.cat([target[..., 0:2] + offsets, target[..., 2:4]], dim=-1)
        pred_corners = xywh_to_corners(pred_boxes)
        true_corners = xywh_to_corners(true_boxes)

        with torch.no_grad():
            # cible d'objectness : la qualite de la boite, pas un simple oui/non.
            # detach obligatoire, sinon le reseau degrade ses boites pour faire
            # baisser sa propre cible.
            obj_target = box_iou_pairwise(pred_corners, true_corners).clamp(0.0, 1.0)
            ignore = _ignore_mask(pred_corners, true_corners, obj, cfg.ignore_iou)

        noobj = ~obj & ~ignore

        # sqrt sur w/h : equilibre l'erreur entre petites et grosses boites
        coord = (
            F.mse_loss(pred_xy[obj], target[..., 0:2][obj], reduction="sum")
            + F.mse_loss(torch.sqrt(pred_wh[obj].clamp(min=1e-6)),
                         torch.sqrt(target[..., 2:4][obj].clamp(min=1e-6)),
                         reduction="sum")
        ) * cfg.lambda_coord

        obj_loss = F.binary_cross_entropy_with_logits(
            obj_logit[obj], obj_target[obj], reduction="sum"
        ) * cfg.lambda_obj
        noobj_loss = F.binary_cross_entropy_with_logits(
            obj_logit[noobj], torch.zeros_like(obj_logit[noobj]), reduction="sum"
        ) * cfg.lambda_noobj

        class_loss = F.cross_entropy(
            cls_logits[obj], target[..., 5:][obj].argmax(dim=-1), reduction="sum"
        ) * cfg.lambda_class

        terms = {"coord": coord, "obj": obj_loss, "noobj": noobj_loss, "class": class_loss}
        total = sum(terms.values()) / n
        return total, {k: (v / n).item() for k, v in terms.items()}


def _ignore_mask(
    pred_corners: torch.Tensor,
    true_corners: torch.Tensor,
    obj: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Anchors non responsables dont la boite recouvre quand meme bien un objet.

    Sans ce masque, un anchor voisin qui predit correctement l'objet est pousse
    vers une confiance nulle : le reseau recoit des signaux contradictoires et
    sa confiance monte tres lentement.
    """
    mask = torch.zeros_like(obj)
    for image in range(pred_corners.shape[0]):
        truths = true_corners[image][obj[image]]  # (G, 4)
        if truths.numel() == 0:
            continue
        ious = box_iou(pred_corners[image].reshape(-1, 4), truths)  # (S*S*B, G)
        mask[image] = (ious.max(dim=1).values > threshold).view(mask.shape[1:])
    return mask
