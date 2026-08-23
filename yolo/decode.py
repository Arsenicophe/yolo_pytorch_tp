"""Decodage des sorties brutes du modele en boites exploitables.

Le modele sort un tenseur (N, B*(5+C), S, S). On le remet en forme, puis on
applique les formules YOLO pour transformer (tx, ty, tw, th) en boites
(cx, cy, w, h) normalisees dans [0, 1]. Les classes sont mutuellement
exclusives par anchor (softmax), coherent avec la CrossEntropyLoss.
"""

import torch

from config import ANCHORS, B, C, S


def reshape_output(pred: torch.Tensor) -> torch.Tensor:
    """(N, B*(5+C), S, S) -> (N, S, S, B, 5+C)."""
    N = pred.shape[0]
    pred = pred.view(N, B, 5 + C, S, S)
    return pred.permute(0, 3, 4, 1, 2).contiguous()


def decode_predictions(
    pred: torch.Tensor, anchors: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode les sorties brutes en boites normalisees + scores.

    Entree  : pred (N, B*(5+C), S, S) ou deja (N, S, S, B, 5+C).
    Sortie (boites normalisees dans [0, 1]) :
        boxes_xywh  : (N, S, S, B, 4)  au format (cx, cy, w, h)
        confidence  : (N, S, S, B, 1)  = sigma(obj)
        class_probs : (N, S, S, B, C)  = softmax(cls)

    Formules (cellule (i=ligne, j=colonne), anchor (pw, ph) en unites de grille) :
        cx = (sigma(tx) + j) / S,  cy = (sigma(ty) + i) / S
        w  = pw * exp(tw) / S,     h  = ph * exp(th) / S
    """
    if anchors is None:
        anchors = ANCHORS
    if pred.dim() == 4:
        pred = reshape_output(pred)
    device = pred.device
    anchors = anchors.to(device)

    tx, ty, tw, th = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    tobj, tcls = pred[..., 4], pred[..., 5:]

    cell_j = torch.arange(S, device=device).view(1, S).expand(S, S)
    cell_i = torch.arange(S, device=device).view(S, 1).expand(S, S)
    cell_j = cell_j.unsqueeze(0).unsqueeze(-1)
    cell_i = cell_i.unsqueeze(0).unsqueeze(-1)

    bx = (torch.sigmoid(tx) + cell_j) / S
    by = (torch.sigmoid(ty) + cell_i) / S
    bw = anchors[:, 0] * torch.exp(tw) / S
    bh = anchors[:, 1] * torch.exp(th) / S
    boxes_xywh = torch.stack([bx, by, bw, bh], dim=-1)

    confidence = torch.sigmoid(tobj).unsqueeze(-1)
    class_probs = torch.softmax(tcls, dim=-1)
    return boxes_xywh, confidence, class_probs
