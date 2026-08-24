"""Detecteur : backbone (fine + coarse) + tete YOLO avec PASSTHROUGH.

La tete rebranche la carte fine dans la couche finale via un reorg
(space-to-depth), comme YOLOv2, pour mieux voir les petits objets.
Sortie brute : (N, B*(5+C), S, S). Pas d'activation finale (voir decode/loss).
"""

import torch
import torch.nn as nn

from config import Config
from model.backbone import BackbonePretrained


class ConvBlock(nn.Module):
    """Conv k×k -> BatchNorm -> LeakyReLU(0.1). `kernel_size=1` pour un 1×1."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


def reorg(x: torch.Tensor, stride: int = 2) -> torch.Tensor:
    """space_to_depth : (N, C, H, W) -> (N, C*stride^2, H/stride, W/stride).

    Regroupe chaque bloc `stride x stride` de pixels dans la dimension des
    canaux. Rearrangement sans perte : aucune valeur n'est jetee.
    """
    n, c, h, w = x.shape
    x = x.view(n, c, h // stride, stride, w // stride, stride)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    return x.view(n, c * stride * stride, h // stride, w // stride)


class TinyYOLO(nn.Module):
    def __init__(self, cfg: Config, backbone: nn.Module | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone or BackbonePretrained(freeze=cfg.freeze_backbone)
        # Le backbone renvoie fine (256 canaux) et coarse (512 canaux).
        self.reduce = ConvBlock(256, 64, kernel_size=1)  # compresse la carte fine
        self.neck = ConvBlock(768, 512)  # reorg(64) -> 256 ; +512 coarse = 768
        self.head = nn.Conv2d(512, cfg.b * (5 + cfg.c), kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (N, 3, IMG_SIZE, IMG_SIZE) -> (N, B*(5+C), S, S)."""
        fine, coarse = self.backbone(x)
        merged = torch.cat([reorg(self.reduce(fine), stride=2), coarse], dim=1)
        return self.head(self.neck(merged))
