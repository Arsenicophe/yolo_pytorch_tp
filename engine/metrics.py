"""Metriques de detection : AP par classe (protocole VOC) et mAP.

La val loss ne dit pas si le modele detecte quoi que ce soit : avec 1 280 anchors
par image dont ~1 273 vides, le terme noobj la domine, et elle peut baisser
regulierement pendant que rien n'est detecte. La mAP est la metrique qui repond
vraiment a la question.

Protocole, une classe a la fois :
  1. toutes les detections du dataset, triees par score decroissant
  2. matching greedy par IoU ; une verite terrain ne peut etre matchee qu'une fois
  3. precision/rappel cumules, AP par interpolation tous points (VOC 2010+ / COCO)
  4. une classe sans aucune verite terrain est EXCLUE de la moyenne : la compter 0
     ecraserait la mAP alors qu'elle ne mesure rien
"""

from typing import NamedTuple

import numpy as np
import torch

from config import Config
from yolo.boxes import box_iou, xywh_to_corners
from yolo.nms import yolo_eval


def map_key(iou_threshold: float) -> str:
    """Cle de sortie pour la mAP a un seuil IoU donne, ex. 'mAP@0.5' ou 'mAP@0.75'.

    Derivee du seuil plutot que fixe : `map_iou` est overridable via
    `--override map_iou=0.75`, et un run a ce seuil ne doit pas se retrouver
    etiquete "mAP@0.5" dans TensorBoard/metrics.csv/HPARAMS.
    """
    return f"mAP@{iou_threshold:g}"


class Detections(NamedTuple):
    boxes: torch.Tensor    # (n, 4) coins, coordonnees normalisees
    scores: torch.Tensor   # (n,)
    classes: torch.Tensor  # (n,)


class GroundTruth(NamedTuple):
    boxes: torch.Tensor    # (m, 4) coins, coordonnees normalisees
    classes: torch.Tensor  # (m,)


def match_detections(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float,
) -> np.ndarray:
    """Matching greedy par score decroissant -> vecteur binaire tp.

    Une verite terrain deja matchee ne peut plus l'etre : une seconde detection
    sur le meme objet est un faux positif, pas un doublon gratuit.
    """
    order = torch.argsort(pred_scores, descending=True)
    tp = np.zeros(len(order), dtype=np.int64)
    if len(gt_boxes) == 0 or len(order) == 0:
        return tp

    ious = box_iou(pred_boxes[order], gt_boxes)  # (n, m)
    taken = torch.zeros(len(gt_boxes), dtype=torch.bool)
    for rank in range(len(order)):
        candidates = ious[rank].clone()
        candidates[taken] = -1.0
        best = int(candidates.argmax())
        if candidates[best] >= iou_threshold:
            tp[rank] = 1
            taken[best] = True
    return tp


def average_precision(tp: np.ndarray, n_gt: int) -> float:
    """AP VOC par interpolation tous points. `tp` est deja trie par score."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0

    true_positives = np.cumsum(tp)
    false_positives = np.cumsum(1 - tp)
    recall = true_positives / n_gt
    precision = true_positives / np.maximum(true_positives + false_positives, 1e-9)

    # enveloppe decroissante de la precision, puis aire sous la courbe
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    steps = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]).sum())


class MeanAveragePrecision:
    """Accumule des detections puis calcule AP par classe, mAP, precision, rappel."""

    def __init__(self, cfg: Config, iou_threshold: float | None = None) -> None:
        self.cfg = cfg
        self.iou_threshold = cfg.map_iou if iou_threshold is None else iou_threshold
        self.map_key = map_key(self.iou_threshold)
        self._scores: list[list[float]] = [[] for _ in range(cfg.c)]
        self._tp: list[list[int]] = [[] for _ in range(cfg.c)]
        self._n_gt = [0] * cfg.c

    def update(self, preds: list[Detections], truths: list[GroundTruth]) -> None:
        for pred, truth in zip(preds, truths):
            for cls in range(self.cfg.c):
                gt_boxes = truth.boxes[truth.classes == cls]
                self._n_gt[cls] += len(gt_boxes)

                keep = pred.classes == cls
                if not bool(keep.any()):
                    continue
                boxes, scores = pred.boxes[keep], pred.scores[keep]
                tp = match_detections(boxes, scores, gt_boxes, self.iou_threshold)
                self._scores[cls].extend(scores.sort(descending=True).values.tolist())
                self._tp[cls].extend(tp.tolist())

    def compute(self) -> dict[str, float]:
        out: dict[str, float] = {}
        aps: list[float] = []
        total_tp = total_pred = total_gt = 0

        for cls, name in enumerate(self.cfg.classes):
            scores = np.array(self._scores[cls])
            tp = np.array(self._tp[cls], dtype=np.int64)
            if len(tp):  # re-trier : update() a concatene plusieurs images
                order = np.argsort(-scores, kind="stable")
                tp = tp[order]
                scores = scores[order]

            ap = average_precision(tp, self._n_gt[cls])
            out[f"AP/{name}"] = ap
            out[f"n_gt/{name}"] = float(self._n_gt[cls])
            if not np.isnan(ap):
                aps.append(ap)

            above = scores >= self.cfg.score_threshold
            total_tp += int(tp[above].sum())
            total_pred += int(above.sum())
            total_gt += self._n_gt[cls]

        out[self.map_key] = float(np.mean(aps)) if aps else float("nan")
        out["precision"] = total_tp / total_pred if total_pred else 0.0
        out["recall"] = total_tp / total_gt if total_gt else 0.0
        return out


def labels_to_ground_truth(labels: torch.Tensor) -> GroundTruth:
    """Labels YOLO bruts (n, 5) -> boites coins normalisees + classes."""
    if labels.numel() == 0:
        return GroundTruth(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))
    return GroundTruth(xywh_to_corners(labels[:, 1:5]), labels[:, 0].long())


def predictions_to_detections(pred: torch.Tensor, cfg: Config) -> list[Detections]:
    """Decode un batch en detections normalisees, avec les seuils d'EVALUATION.

    yolo_eval remet les boites a l'echelle image ; on lui passe (1, 1) pour
    rester en coordonnees normalisees, ce qui suffit a la mAP.

    Les seuils sont ceux d'evaluation, pas ceux d'inference : l'AP integre la
    courbe precision-rappel sur toute la plage de scores, la calculer sur des
    detections deja coupees a 0,3 la tronquerait a droite et la sous-estimerait.
    """
    detections = []
    for n in range(pred.shape[0]):
        scores, boxes, classes = yolo_eval(
            pred[n:n + 1], cfg, (1, 1),
            score_threshold=cfg.eval_score_threshold,
            max_boxes=cfg.eval_max_boxes,
        )
        detections.append(Detections(boxes, scores, classes))
    return detections
