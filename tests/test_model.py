import torch

from config import B, C, IMG_SIZE, S
from model.backbone import BackbonePretrained
from model.detector import TinyYOLO, reorg


def test_reorg_shape_and_value_preserving():
    x = torch.arange(2 * 8 * 4 * 4).float().reshape(2, 8, 4, 4)
    y = reorg(x, stride=2)
    # (N, C, H, W) -> (N, C*4, H/2, W/2)
    assert y.shape == (2, 32, 2, 2)
    # rearrangement sans perte : mêmes valeurs, juste deplacees
    assert torch.allclose(x.sum(), y.sum())
    assert torch.equal(torch.sort(x.flatten()).values, torch.sort(y.flatten()).values)


def test_pretrained_backbone_shape():
    bb = BackbonePretrained(freeze=True)
    x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    fine, coarse = bb(x)
    assert fine.shape == (2, 256, 2 * S, 2 * S)
    assert coarse.shape == (2, 512, S, S)
    assert all(not p.requires_grad for p in bb.parameters())


def test_detector_shape():
    x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    out = TinyYOLO()(x)
    assert out.shape == (2, B * (5 + C), S, S)
