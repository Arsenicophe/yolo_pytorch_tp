import torch

from config import Config
from model.backbone import BackbonePretrained
from model.detector import TinyYOLO, reorg


def _small_cfg() -> Config:
    return Config(img_size=64, s=2)


def test_reorg_shape_and_value_preserving():
    x = torch.arange(2 * 8 * 4 * 4).float().reshape(2, 8, 4, 4)
    y = reorg(x, stride=2)
    assert y.shape == (2, 32, 2, 2)
    assert torch.allclose(x.sum(), y.sum())
    assert torch.equal(torch.sort(x.flatten()).values, torch.sort(y.flatten()).values)


def test_pretrained_backbone_shape():
    cfg = _small_cfg()
    bb = BackbonePretrained(freeze=True)
    fine, coarse = bb(torch.randn(2, 3, cfg.img_size, cfg.img_size))
    assert fine.shape == (2, 256, 2 * cfg.s, 2 * cfg.s)
    assert coarse.shape == (2, 512, cfg.s, cfg.s)
    assert all(not p.requires_grad for p in bb.parameters())


def test_detector_output_shape_follows_config():
    cfg = _small_cfg()
    out = TinyYOLO(cfg)(torch.randn(2, 3, cfg.img_size, cfg.img_size))
    assert out.shape == (2, cfg.b * (5 + cfg.c), cfg.s, cfg.s)


def test_detector_head_adapts_to_a_different_class_count():
    cfg = Config(img_size=64, s=2, classes=("car", "truck"))
    out = TinyYOLO(cfg)(torch.randn(1, 3, cfg.img_size, cfg.img_size))
    assert out.shape == (1, cfg.b * (5 + 2), cfg.s, cfg.s)
