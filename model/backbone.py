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
        # conv1/bn1/layer1/layer2 : en amont de layer3, jamais exposes via
        # `layers=` (voir set_frozen), mais doivent aussi repasser en train()
        # si tout le backbone est degele (layers=None)
        self._base_blocks: list[nn.Module] = [net.conv1, net.bn1, net.layer1, net.layer2]
        # noms des blocs ("base", "layer3", "layer4") actuellement entraines :
        # poids degeles ET BatchNorm en mode train (suit les nouvelles donnees)
        self._unfrozen: set[str] = set()

        self.frozen = freeze
        if freeze:
            for p in self.parameters():
                p.requires_grad = False
        else:
            self._unfrozen = {"base", *self._named_blocks}

        # buffers (pas parametres) : suivent le .to(device) du modele
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def set_frozen(self, frozen: bool, layers: Sequence[str] | None = None) -> None:
        """Gele ou degele le backbone ; `layers` restreint aux blocs nommes.

        Met aussi a jour quels blocs repassent en mode train BatchNorm (voir
        train()) : un bloc gele reste fige sur ses statistiques existantes,
        seul un bloc reellement entraine doit voir ses BatchNorm suivre les
        nouvelles donnees.
        """
        if layers is None:
            targets: list[nn.Module] = [self]
            names = {"base", *self._named_blocks}
        else:
            unknown = set(layers) - set(self._named_blocks)
            if unknown:
                raise ValueError(f"couche(s) inconnue(s) : {sorted(unknown)}, "
                                 f"attendu parmi {sorted(self._named_blocks)}")
            targets = [self._named_blocks[name] for name in layers]
            names = set(layers)

        for module in targets:
            for p in module.parameters():
                p.requires_grad = not frozen

        if frozen:
            self._unfrozen -= names
        else:
            self._unfrozen |= names

        self.frozen = frozen and layers is None
        self.train(self.training)  # reapplique immediatement l'etat BatchNorm correct

    def train(self, mode: bool = True) -> "BackbonePretrained":
        super().train(mode)
        if mode:
            # Regle : la BatchNorm d'un bloc ne suit les nouvelles donnees que
            # si CE bloc est entraine. Un bloc gele reste fige sur ses stats
            # existantes meme s'il est en aval d'un bloc degele : layer3/layer4
            # degeles ne changent rien a ce que voient conv1/bn1/layer1/layer2,
            # qui sont en amont, pas en aval.
            # (on remet chaque bloc en eval individuellement, plutot que via
            # self.eval(), pour ne pas ecraser self.training qui doit rester True)
            for block in (*self._base_blocks, *self._named_blocks.values()):
                block.eval()
            if "base" in self._unfrozen:
                for block in self._base_blocks:
                    block.train()
            for name, block in self._named_blocks.items():
                if name in self._unfrozen:
                    block.train()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad() if self.frozen else torch.enable_grad():
            x = (x - self.mean) / self.std
            fine = self.stem(x)
            coarse = self.layer4(fine)
        return fine, coarse
