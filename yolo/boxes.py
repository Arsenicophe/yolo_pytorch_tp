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
    """IoU entre chaque paire de boites au format coins.

    (..., N, 4) x (..., M, 4) -> (..., N, M). Les dimensions de tete sont
    diffusees, ce qui permet de traiter un batch entier d'un coup.
    """
    a = boxes1.unsqueeze(-2)  # (..., N, 1, 4)
    b = boxes2.unsqueeze(-3)  # (..., 1, M, 4)
    inter = _intersection_area(a, b)
    union = _area(a) + _area(b) - inter
    # Boites identiques (meme degenerees) ont IoU=1, sinon utiliser union
    return torch.where(union > 0, inter / union, torch.ones_like(inter))


def box_iou_pairwise(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU element par element entre deux tenseurs de meme forme (..., 4) -> (...).

    Contrairement a box_iou, ne calcule aucun produit croise : la boite i de `a`
    n'est comparee qu'a la boite i de `b`.
    """
    inter = _intersection_area(a, b)
    union = _area(a) + _area(b) - inter
    # Boites identiques (meme degenerees) ont IoU=1, sinon utiliser union
    return torch.where(union > 0, inter / union, torch.ones_like(inter))


def _intersection_area(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x1 = torch.maximum(a[..., 0], b[..., 0])
    y1 = torch.maximum(a[..., 1], b[..., 1])
    x2 = torch.minimum(a[..., 2], b[..., 2])
    y2 = torch.minimum(a[..., 3], b[..., 3])
    return (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)


def _area(boxes: torch.Tensor) -> torch.Tensor:
    return ((boxes[..., 2] - boxes[..., 0]).clamp(min=0)
            * (boxes[..., 3] - boxes[..., 1]).clamp(min=0))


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
