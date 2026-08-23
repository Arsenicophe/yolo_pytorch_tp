"""Geometrie des boites : conversions de format et IoU.

Deux formats de boites :
    "xywh"  : (cx, cy, w, h)   -> centre + taille
    "coins" : (x1, y1, x2, y2) -> coin haut-gauche + coin bas-droite
Toutes les fonctions acceptent un tenseur de forme (..., 4).
"""

import torch


def xywh_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    cx = boxes[..., 0]
    cy = boxes[..., 1]
    w = boxes[..., 2]
    h = boxes[..., 3]
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def corners_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    x1 = boxes[..., 0]
    y1 = boxes[..., 1]
    x2 = boxes[..., 2]
    y2 = boxes[..., 3]
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)


def box_iou(boxes1: torch.Tensor, 
            boxes2: torch.Tensor) -> torch.Tensor:
    """IoU entre chaque paire de boites au format coins. boxes1: (N,4), boxes2: (M,4) -> (N, M)."""
    x1 = torch.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = torch.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = torch.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = torch.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter

    return inter / union.clamp(min=1e-6)


def wh_iou(wh1: torch.Tensor, 
           wh2: torch.Tensor) -> torch.Tensor:
    """IoU entre dimensions (w, h) en supposant les boites centrees. wh1: (N,2), wh2: (M,2) -> (N, M)."""
    inter_w = torch.minimum(wh1[:, None, 0], wh2[None, :, 0])
    inter_h = torch.minimum(wh1[:, None, 1], wh2[None, :, 1])
    inter = inter_w * inter_h

    area1 = wh1[:, 0] * wh1[:, 1]
    area2 = wh2[:, 0] * wh2[:, 1]
    union = area1[:, None] + area2[None, :] - inter

    return inter / union.clamp(min=1e-6)
