"""Decodage des sorties brutes du modele en boites exploitables.

Le modele sort un tenseur (N, B*(5+C), S, S). On le remet en forme, puis on
applique les formules YOLO pour transformer (tx, ty, tw, th) en boites (cx, cy, w, h)
normalisees dans [0, 1].
"""

import torch

from config import S, B, C, ANCHORS


def reshape_output(pred):
    """(N, B*(5+C), S, S) -> (N, S, S, B, 5+C).

    Fourni : c'est juste de la mise en forme, pas de logique YOLO ici.
    """
    N = pred.shape[0]
    pred = pred.view(N, B, 5 + C, S, S)
    pred = pred.permute(0, 3, 4, 1, 2).contiguous()  # (N, S, S, B, 5+C)
    return pred


def decode_predictions(pred, anchors=None):
    """Decode les sorties brutes en boites normalisees + scores.

    Entree  : pred (N, B*(5+C), S, S) OU deja (N, S, S, B, 5+C).
    Sortie (tous en [0, 1] pour les boites) :
        boxes_xywh    : (N, S, S, B, 4)  au format (cx, cy, w, h)
        confidence    : (N, S, S, B, 1)  = sigma(obj)
        class_probs   : (N, S, S, B, C)  = sigma(cls)

    Rappels (cellule (i=ligne, j=colonne), anchor (pw, ph) en unites de grille) :
        cx = (sigma(tx) + j) / S
        cy = (sigma(ty) + i) / S
        w  = pw * exp(tw) / S
        h  = ph * exp(th) / S
    """
    if anchors is None:
        anchors = ANCHORS
    if pred.dim() == 4:
        pred = reshape_output(pred)
    N = pred.shape[0]
    device = pred.device
    anchors = anchors.to(device)

    tx = pred[..., 0]
    ty = pred[..., 1]
    tw = pred[..., 2]
    th = pred[..., 3]
    tobj = pred[..., 4]
    tcls = pred[..., 5:]

    # Grilles d'offsets : cell_j (colonnes) et cell_i (lignes), forme (S, S).
    # TODO(1): construire cell_j et cell_i avec torch.arange + broadcasting,
    #          par ex. cell_j[i, j] = j et cell_i[i, j] = i (sur 'device').

    cell_j = torch.arange(S, device=device).view(1, S).expand(S, S)
    cell_i = torch.arange(S, device=device).view(S, 1).expand(S, S)

    cell_j = cell_j.unsqueeze(0).unsqueeze(-1)
    cell_i = cell_i.unsqueeze(0).unsqueeze(-1)

    # TODO(2): appliquer les formules ci-dessus.
    bx = (torch.sigmoid(tx) + cell_j) / S 
    by = (torch.sigmoid(tx) + cell_i) / S 
    pw = anchors[:, 0]
    ph = anchors[:, 1]  
    bw = pw * torch.exp(tw) / S      
    bh = ph * torch.exp(th) / S     
    boxes_xywh = torch.stack([bx, by, bw, bh], dim=-1)

    confidence = torch.sigmoid(tobj).unsqueeze(-1) ; 
    class_probs = torch.sigmoid(tcls)
    return boxes_xywh, confidence, class_probs