"""Decodage des sorties brutes du modele en boites exploitables.

Le modele sort un tenseur (N, B*(5+C), S, S). On le remet en forme, puis on
applique les formules YOLO pour transformer (tx, ty, tw, th) en boites
(cx, cy, w, h) normalisees dans [0, 1]. Les classes sont mutuellement
exclusives par anchor (softmax), coherent avec la CrossEntropyLoss.
"""

import torch

from config import Config


def reshape_output(pred: torch.Tensor, cfg: Config) -> torch.Tensor:
    """(N, B*(5+C), S, S) -> (N, S, S, B, 5+C)."""
    n = pred.shape[0]
    pred = pred.view(n, cfg.b, 5 + cfg.c, cfg.s, cfg.s)
    return pred.permute(0, 3, 4, 1, 2).contiguous()


def cell_offsets(cfg: Config, device: torch.device | str = "cpu") -> torch.Tensor:
    """Indices (j, i) de chaque cellule, en forme (1, S, S, 1, 2) prete a diffuser.

    j est la colonne (axe x), i la ligne (axe y) : c'est l'ordre attendu par
    (cx, cy). Partage entre le decodage et la loss pour eviter deux conventions.
    """
    rng = torch.arange(cfg.s, device=device, dtype=torch.float32)
    j = rng.view(1, cfg.s).expand(cfg.s, cfg.s)
    i = rng.view(cfg.s, 1).expand(cfg.s, cfg.s)
    return torch.stack([j, i], dim=-1).view(1, cfg.s, cfg.s, 1, 2)


def decode_predictions(
    pred: torch.Tensor, cfg: Config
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
    if pred.dim() == 4:
        pred = reshape_output(pred, cfg)

    anchors = cfg.anchors_tensor(pred.device)
    offsets = cell_offsets(cfg, pred.device)

    xy = (torch.sigmoid(pred[..., 0:2]) + offsets) / cfg.s
    wh = anchors * torch.exp(pred[..., 2:4]) / cfg.s
    boxes_xywh = torch.cat([xy, wh], dim=-1)

    confidence = torch.sigmoid(pred[..., 4:5])
    class_probs = torch.softmax(pred[..., 5:], dim=-1)
    return boxes_xywh, confidence, class_probs
