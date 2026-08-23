"""Backbone resnet18 pre-entraine, adapte au schema PASSTHROUGH de YOLOv2.

Renvoie deux cartes de features :
    fine   : (N, 256, S*2, S*2)  -> details fins (÷16), pour les petits objets
    coarse : (N, 512, S, S)      -> semantique profonde (÷32), grille de detection
La tete (model/detector.py) fusionne les deux via un reorg (space-to-depth).
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class BackbonePretrained(nn.Module):
    """resnet18 (ImageNet) coupe en deux : jusqu'a layer3 (fine) et layer4 (coarse).

    Les images arrivent en [0, 1] ; la normalisation ImageNet est appliquee ici.
    `freeze=True` gele les poids et fige BatchNorm en eval (transfer learning
    classique : seule la tete de detection apprend).
    """

    def __init__(self, freeze: bool = True) -> None:
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3,  # -> (N, 256, S*2, S*2)
        )
        self.layer4 = net.layer4  # -> (N, 512, S, S)

        self.frozen = freeze
        if freeze:
            for p in self.parameters():
                p.requires_grad = False

        # buffers (pas parametres) : suivent le .to(device) du modele
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], requires_grad= False).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], requires_grad= False).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> "BackbonePretrained":
        super().train(mode)
        if self.frozen:
            self.stem.eval()
            self.layer4.eval() # fige les stats de BatchNorm du backbone gele
        return self
    
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x - self.mean) / self.std
        fine = self.stem(x)
        coarse = self.layer4(fine)
        return fine, coarse
