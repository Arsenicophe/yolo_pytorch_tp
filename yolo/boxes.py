"""Geometrie des boites : conversions de format et IoU.

Deux formats de boites :
- "xywh"  : (cx, cy, w, h)      -> centre + taille
- "coins" : (x1, y1, x2, y2)    -> coin haut-gauche + coin bas-droite
Toutes les fonctions acceptent un tenseur de forme (..., 4).
"""

import torch


def xywh_to_corners(boxes):
    cx = boxes[..., 0]
    cy = boxes[..., 1]
    w  = boxes[..., 2]
    h  = boxes[..., 3]

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    return torch.stack([x1, y1, x2, y2], dim=-1)


def corners_to_xywh(boxes):
    x1 = boxes[..., 0]
    y1 = boxes[..., 1]
    x2 = boxes[..., 2]
    y2 = boxes[..., 3]

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1

    return torch.stack([cx, cy, w, h], dim=-1)


def box_iou(boxes1, boxes2):
    """IoU entre chaque paire.

    boxes1 : (N, 4) au format (x1, y1, x2, y2)
    boxes2 : (M, 4) au format (x1, y1, x2, y2)

    Retour : (N, M)
    """

    # Coins de l'intersection
    x1 = torch.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = torch.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = torch.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = torch.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    # Largeur / hauteur de l'intersection
    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h

    # Aires des boîtes
    area1 = (
        (boxes1[:, 2] - boxes1[:, 0])
        * (boxes1[:, 3] - boxes1[:, 1])
    )

    area2 = (
        (boxes2[:, 2] - boxes2[:, 0])
        * (boxes2[:, 3] - boxes2[:, 1])
    )

    # Union
    union = area1[:, None] + area2[None, :] - inter

    # IoU
    return inter / union.clamp(min=1e-6)


def wh_iou(wh1, wh2):
    """IoU entre dimensions (w,h) en supposant les boîtes centrées.

    wh1 : (N,2)
    wh2 : (M,2)

    Retour : (N,M)
    """

    inter_w = torch.minimum(wh1[:, None, 0], wh2[None, :, 0])
    inter_h = torch.minimum(wh1[:, None, 1], wh2[None, :, 1])

    inter = inter_w * inter_h

    area1 = wh1[:, 0] * wh1[:, 1]
    area2 = wh2[:, 0] * wh2[:, 1]

    union = area1[:, None] + area2[None, :] - inter

    return inter / union.clamp(min=1e-6)