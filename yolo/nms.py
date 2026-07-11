"""Filtrage par score + Non-Max Suppression + evaluation complete.

C'est le coeur du TP Coursera original (yolo_filter_boxes / yolo_non_max_suppression /
yolo_eval), version PyTorch. On travaille ici sur des boites APLATIES : on a deja
"oublie" la grille, chaque ligne est une boite candidate.
"""

import torch

from torchvision.ops import nms as torchvision_nms

from config import S, B, C, SCORE_THRESHOLD, IOU_THRESHOLD, MAX_BOXES
from yolo.boxes import xywh_to_corners, box_iou
from yolo.decode import decode_predictions


def filter_boxes(boxes, confidence, class_probs, threshold=SCORE_THRESHOLD):
    box_scores = confidence * class_probs          # (K, C)

    box_class_scores, box_classes = torch.max(
        box_scores,
        dim=-1
    )

    mask = box_class_scores >= threshold

    scores = box_class_scores[mask]
    boxes = boxes[mask]
    classes = box_classes[mask]

    return scores, boxes, classes



def nms(boxes, scores, iou_threshold=IOU_THRESHOLD, max_boxes=MAX_BOXES):
    """Non-Max Suppression avec torchvision.

    boxes  : (P, 4) au format (x1, y1, x2, y2)
    scores : (P,)

    Retour :
        LongTensor des indices des boîtes gardées,
        triés par score décroissant.
    """

    keep = torchvision_nms(boxes, scores, iou_threshold)

    return keep[:max_boxes]


def yolo_eval(pred, image_shape=(720, 1280), max_boxes=MAX_BOXES,
              score_threshold=SCORE_THRESHOLD, iou_threshold=IOU_THRESHOLD):
    """Chaine complete pour UNE image : sorties brutes -> boites finales a l'echelle image."""

    if pred.dim() == 3:
        pred = pred.unsqueeze(0)

    boxes_xywh, confidence, class_probs = decode_predictions(pred)

    # Aplatir la grille -> (K, ...)
    boxes_xywh = boxes_xywh[0].reshape(-1, 4)
    confidence = confidence[0].reshape(-1, 1)
    class_probs = class_probs[0].reshape(-1, C)

    # 1) Conversion xywh -> coins
    boxes = xywh_to_corners(boxes_xywh)

    # 2) Filtrage par score
    scores, boxes, classes = filter_boxes(
        boxes,
        confidence,
        class_probs,
        threshold=score_threshold
    )

    # 3) NMS
    keep = nms(
        boxes,
        scores,
        iou_threshold=iou_threshold,
        max_boxes=max_boxes
    )

    scores = scores[keep]
    boxes = boxes[keep]
    classes = classes[keep]

    # 4) Passage en pixels
    height, width = image_shape

    boxes[:, [0, 2]] *= width   # x1, x2
    boxes[:, [1, 3]] *= height  # y1, y2

    return scores, boxes, classes
