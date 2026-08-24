"""Backbone resnet18 pre-entraine, adapte au schema PASSTHROUGH de YOLOv2.

Renvoie deux cartes de features :
    fine   : (N, 256, S*2, S*2)  -> details fins (÷16), pour les petits objets
    coarse : (N, 512, S, S)      -> semantique profonde (÷32), grille de detection
La tete (model/detector.py) fusionne les deux via un reorg (space-to-depth).
"""

from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class BackbonePretrained(nn.Module):
    """resnet18 (ImageNet) coupe en deux : jusqu'a layer3 (fine) et layer4 (coarse).

    Les images arrivent en [0, 1] ; la normalisation ImageNet est appliquee ici.
    `freeze=True` gele les poids et fige BatchNorm en eval. set_frozen() permet
    de degeler en cours d'entrainement (voir engine/train.py).
    """

    def __init__(self, freeze: bool = True) -> None:
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3,  # -> (N, 256, S*2, S*2)
        )
        self.layer4 = net.layer4  # -> (N, 512, S, S)
        # layer3 est le dernier bloc de stem ; le nommer permet de le degeler seul
        self._named_blocks: dict[str, nn.Module] = {
            "layer3": net.layer3,
            "layer4": net.layer4,
        }

        self.frozen = freeze
        if freeze:
            for p in self.parameters():
                p.requires_grad = False

        # buffers (pas parametres) : suivent le .to(device) du modele
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def set_frozen(self, frozen: bool, layers: Sequence[str] | None = None) -> None:
        """Gele ou degele le backbone ; `layers` restreint aux blocs nommes.

        Repasse aussi les BatchNorm concernees en mode train : sans ca les poids
        se degelent mais les statistiques restent figees sur celles d'ImageNet,
        et le degel n'apporte presque rien.
        """
        if layers is None:
            targets: list[nn.Module] = [self]
        else:
            unknown = set(layers) - set(self._named_blocks)
            if unknown:
                raise ValueError(f"couche(s) inconnue(s) : {sorted(unknown)}, "
                                 f"attendu parmi {sorted(self._named_blocks)}")
            targets = [self._named_blocks[name] for name in layers]

        for module in targets:
            for p in module.parameters():
                p.requires_grad = not frozen
            module.train(not frozen)

        self.frozen = frozen and layers is None

    def train(self, mode: bool = True) -> "BackbonePretrained":
        super().train(mode)
        if self.frozen:
            self.stem.eval()
            self.layer4.eval()  # fige les stats de BatchNorm du backbone gele
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad() if self.frozen else torch.enable_grad():
            x = (x - self.mean) / self.std
            fine = self.stem(x)
            coarse = self.layer4(fine)
        return fine, coarse
