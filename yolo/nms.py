"""Filtrage par score + Non-Max Suppression + evaluation complete.

Reprend yolo_filter_boxes / yolo_non_max_suppression / yolo_eval du TP Coursera
original, en PyTorch. Travaille sur des boites APLATIES (la grille est deja
"oubliee" : chaque ligne est une boite candidate).
"""

import torch
from torchvision.ops import nms as torchvision_nms

from config import C, IOU_THRESHOLD, MAX_BOXES, SCORE_THRESHOLD, Config
from yolo.boxes import xywh_to_corners
from yolo.decode import decode_predictions


def filter_boxes(
    boxes: torch.Tensor,
    confidence: torch.Tensor,
    class_probs: torch.Tensor,
    threshold: float = SCORE_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    box_scores = confidence * class_probs  # (K, C)
    box_class_scores, box_classes = torch.max(box_scores, dim=-1)

    mask = box_class_scores >= threshold
    return box_class_scores[mask], boxes[mask], box_classes[mask]


def nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = IOU_THRESHOLD,
    max_boxes: int = MAX_BOXES,
) -> torch.Tensor:
    """Non-Max Suppression (torchvision). boxes: (P, 4) coins, scores: (P,).

    Retour : indices des boites gardees, triees par score decroissant.
    """
    keep = torchvision_nms(boxes, scores, iou_threshold)
    return keep[:max_boxes]


def yolo_eval(
    pred: torch.Tensor,
    image_shape: tuple[int, int] = (720, 1280),
    max_boxes: int = MAX_BOXES,
    score_threshold: float = SCORE_THRESHOLD,
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chaine complete pour une image : sorties brutes -> boites a l'echelle image."""
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)

    # Config() temporaire : tache 5 fera passer cfg en parametre de yolo_eval.
    boxes_xywh, confidence, class_probs = decode_predictions(pred, Config())
    boxes_xywh = boxes_xywh[0].reshape(-1, 4)
    confidence = confidence[0].reshape(-1, 1)
    class_probs = class_probs[0].reshape(-1, C)

    boxes = xywh_to_corners(boxes_xywh)
    scores, boxes, classes = filter_boxes(boxes, confidence, class_probs, threshold=score_threshold)
    keep = nms(boxes, scores, iou_threshold=iou_threshold, max_boxes=max_boxes)
    scores, boxes, classes = scores[keep], boxes[keep], classes[keep]

    height, width = image_shape
    boxes[:, [0, 2]] *= width
    boxes[:, [1, 3]] *= height
    return scores, boxes, classes
