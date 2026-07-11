"""Backbones (extracteurs de features).

Pour permettre le PASSTHROUGH de YOLOv2, un backbone renvoie DEUX cartes :
    fine   : (N, 256, 26, 26)  -> features detaillees (÷16), pour les petits objets
    coarse : (N, 512, 13, 13)  -> features profondes (÷32), la grille de detection
La tete (model/detector.py) fusionne les deux via un reorg.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ConvBlock(nn.Module):
    """Conv k×k -> BatchNorm -> LeakyReLU(0.1). Brique de base fournie.

    kernel_size=3 par defaut (padding auto) ; passer kernel_size=1 pour un 1×1.
    """

    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Backbone(nn.Module):
    """Petit CNN maison. 416 -> 208 -> 104 -> 52 -> 26 (fine) -> 13 (coarse).

    Canaux conseilles : 3 -> 16 -> 32 -> 64 -> 128 -> 256 (fine), puis 256 -> 512 (coarse).
    Renvoie (fine (N,256,26,26), coarse (N,512,13,13)).
    """

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.b1 = ConvBlock(3, 16)
        self.b2 = ConvBlock(16, 32)
        self.b3 = ConvBlock(32, 64)
        self.b4 = ConvBlock(64, 128)
        self.b5 = ConvBlock(128, 256)
        self.b6 = ConvBlock(256, 512)

    def forward(self, x):
        x = self.pool(self.b1(x))   # 416 -> 208
        x = self.pool(self.b2(x))   # 208 -> 104
        x = self.pool(self.b3(x))   # 104 -> 52
        x = self.pool(self.b4(x))   # 52  -> 26
        fine = self.b5(x)           # (N, 256, 26, 26)
        x = self.pool(fine)         # 26  -> 13
        coarse = self.b6(x)         # (N, 512, 13, 13)
        return fine, coarse


class BackbonePretrained(nn.Module):
    """Backbone pre-entraine (resnet18 ImageNet) -> transfer learning. FOURNI.

    On coupe resnet18 en deux : jusqu'a layer3 (fine, ÷16, 256 canaux) et layer4
    (coarse, ÷32, 512 canaux) -> mêmes formes que le backbone maison. Les images
    arrivent en [0,1] ; on applique ici la normalisation ImageNet. `freeze=True`
    gele les poids (BatchNorm en eval) : seule la tete apprend.
    """

    def __init__(self, freeze=True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3,   # -> (N, 256, 26, 26)
        )
        self.layer4 = net.layer4                  # -> (N, 512, 13, 13)
        self.frozen = freeze
        if freeze:
            for p in self.parameters():
                p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.stem.eval()
            self.layer4.eval()  # fige les stats de BatchNorm du backbone gele
        return self

    def forward(self, x):
        x = (x - self.mean) / self.std
        fine = self.stem(x)
        coarse = self.layer4(fine)
        return fine, coarse
