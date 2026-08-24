"""Filtrage par score + Non-Max Suppression + evaluation complete.

Reprend yolo_filter_boxes / yolo_non_max_suppression / yolo_eval du TP Coursera
original, en PyTorch. Travaille sur des boites APLATIES (la grille est deja
"oubliee" : chaque ligne est une boite candidate).
"""

import torch
from torchvision.ops import batched_nms

from config import Config
from yolo.boxes import xywh_to_corners
from yolo.decode import decode_predictions


def filter_boxes(
    boxes: torch.Tensor,
    confidence: torch.Tensor,
    class_probs: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Garde les boites dont le meilleur score de classe atteint `threshold`."""
    box_scores = confidence * class_probs  # (K, C)
    box_class_scores, box_classes = torch.max(box_scores, dim=-1)

    mask = box_class_scores >= threshold
    return box_class_scores[mask], boxes[mask], box_classes[mask]


def nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    classes: torch.Tensor,
    iou_threshold: float,
    max_boxes: int,
) -> torch.Tensor:
    """Non-Max Suppression INDEPENDANTE PAR CLASSE.

    boxes: (P, 4) coins, scores: (P,), classes: (P,).
    Retour : indices des boites gardees, tries par score decroissant.

    batched_nms et non nms : une NMS class-agnostic supprimerait une voiture
    derriere un camion, ou un pieton devant une voiture, simplement parce que
    les deux boites se recouvrent.
    """
    keep = batched_nms(boxes, scores, classes, iou_threshold)
    return keep[:max_boxes]


def yolo_eval(
    pred: torch.Tensor,
    cfg: Config,
    image_shape: tuple[int, int],
    score_threshold: float | None = None,
    max_boxes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chaine complete pour UNE image : sorties brutes -> boites a l'echelle image.

    image_shape est (hauteur, largeur) de l'image d'origine, en pixels. Aucune
    valeur par defaut : la fournir fausse est silencieux et donne des boites a
    la mauvaise echelle.
    """
    score_threshold = cfg.score_threshold if score_threshold is None else score_threshold
    max_boxes = cfg.max_boxes if max_boxes is None else max_boxes

    if pred.dim() == 3:
        pred = pred.unsqueeze(0)

    boxes_xywh, confidence, class_probs = decode_predictions(pred, cfg)
    boxes_xywh = boxes_xywh[0].reshape(-1, 4)
    confidence = confidence[0].reshape(-1, 1)
    class_probs = class_probs[0].reshape(-1, cfg.c)

    boxes = xywh_to_corners(boxes_xywh).clamp(0.0, 1.0)
    scores, boxes, classes = filter_boxes(boxes, confidence, class_probs, score_threshold)
    keep = nms(boxes, scores, classes, cfg.iou_threshold, max_boxes)
    scores, boxes, classes = scores[keep], boxes[keep], classes[keep]

    height, width = image_shape
    scale = torch.tensor([width, height, width, height],
                         dtype=boxes.dtype, device=boxes.device)
    return scores, boxes * scale, classes
