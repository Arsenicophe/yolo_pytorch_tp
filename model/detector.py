"""Detecteur : backbone (fine + coarse) + tete YOLO avec PASSTHROUGH.

Le backbone renvoie deux cartes ; la tete rebranche la carte fine dans la couche
finale via un reorg (space_to_depth), comme YOLOv2, pour mieux voir les petits objets.
Sortie brute : (N, B*(5+C), S, S). Pas d'activation finale ici (voir decode/loss).
"""

import torch
import torch.nn as nn

from config import B, C, BACKBONE, FREEZE_BACKBONE
from model.backbone import Backbone, BackbonePretrained, ConvBlock


def reorg(x, stride=2):
    """space_to_depth : (N, C, H, W) -> (N, C*stride^2, H/stride, W/stride).

    Regroupe chaque bloc `stride x stride` de pixels dans la dimension des CANAUX.
    Rearrangement SANS perte : aucune valeur n'est jetee, seulement deplacee.
    Ex. (N, 64, 26, 26) --reorg(2)--> (N, 256, 13, 13).
    """
    N, C, H, W = x.shape
    x = x.view(N, C, H // stride, stride, W // stride, stride)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    x = x.view(N, C * stride * stride, H // stride, W // stride) 
    return x


def build_backbone():
    """Choisit le backbone selon config.BACKBONE. Fourni (transfer learning inclus)."""
    if BACKBONE == "pretrained":
        return BackbonePretrained(freeze=FREEZE_BACKBONE)
    return Backbone()


class TinyYOLO(nn.Module):
    def __init__(self, backbone=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else build_backbone()
        # Le backbone renvoie fine (256 canaux) et coarse (512 canaux).
        
        self.reduce = ConvBlock(256, 64, kernel_size=1)  # compresse la carte fine
        self.neck   = ConvBlock(512 + 64 * 4, 512)       # reorg(64) -> 256 ; +512 coarse = 768
        self.head   = nn.Conv2d(512, B * (5 + C), kernel_size=1)

    def forward(self, x):
        """x : (N, 3, IMG_SIZE, IMG_SIZE) -> (N, B*(5+C), S, S)."""
        fine, coarse = self.backbone(x)
        f = self.reduce(fine)              # (N, 64, 26, 26)
        f = reorg(f, 2)                     # (N, 256, 13, 13)
        x = torch.cat([f, coarse], dim=1)  # (N, 768, 13, 13)
        x = self.neck(x)
        return self.head(x)
