import torch

from config import S, B, C
from data.dataset import build_targets


def test_build_targets_single_box():
    # une boite centree, taille 0.2 -> 0.2*S unites de grille
    labels = torch.tensor([[0.0, 0.5, 0.5, 0.2, 0.2]])
    target = build_targets(labels)

    assert target.shape == (S, S, B, 5 + C)
    # exactement une case objet
    assert target[..., 4].sum().item() == 1.0

    # cellule responsable : j = int(0.5*S), i = int(0.5*S)
    i = j = int(0.5 * S)
    # anchor responsable = celui de plus grande IoU wh (ici l'anchor 1)
    a = int(target[i, j, :, 4].argmax())
    assert a == 1

    assert torch.allclose(target[i, j, a, 0:2], torch.tensor([0.5, 0.5]), atol=1e-5)
    assert torch.allclose(target[i, j, a, 2:4], torch.tensor([0.2 * S, 0.2 * S]), atol=1e-5)
    assert target[i, j, a, 4].item() == 1.0
    assert target[i, j, a, 5].item() == 1.0  # classe 0 (one-hot)


def test_build_targets_empty():
    target = build_targets(torch.zeros((0, 5)))
    assert target.shape == (S, S, B, 5 + C)
    assert target.sum().item() == 0.0
