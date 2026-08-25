import torch

from config import Config
from model.backbone import BackbonePretrained


def _small_cfg() -> Config:
    return Config(img_size=64, s=2)


def test_frozen_backbone_produces_no_gradient():
    bb = BackbonePretrained(freeze=True)
    assert all(not p.requires_grad for p in bb.parameters())
    fine, _ = bb(torch.randn(1, 3, 64, 64))
    assert not fine.requires_grad  # no_grad interne : rien a retropropager


def test_unfrozen_backbone_receives_gradient():
    bb = BackbonePretrained(freeze=True)
    bb.set_frozen(False, layers=("layer3", "layer4"))

    _, coarse = bb(torch.randn(1, 3, 64, 64))
    coarse.sum().backward()

    layer4_weight = bb.layer4[0].conv1.weight
    assert layer4_weight.requires_grad
    assert layer4_weight.grad is not None and layer4_weight.grad.abs().sum() > 0


def test_unfreeze_only_touches_the_named_layers():
    bb = BackbonePretrained(freeze=True)
    bb.set_frozen(False, layers=("layer4",))

    assert all(p.requires_grad for p in bb.layer4.parameters())
    assert all(not p.requires_grad for p in bb.stem.parameters())


def test_unfreeze_puts_batchnorm_back_in_train_mode():
    """Piege classique : les poids se degelent mais les BN restent figees."""
    bb = BackbonePretrained(freeze=True)
    bb.train()
    assert not bb.layer4.training

    bb.set_frozen(False, layers=("layer3", "layer4"))
    bb.train()
    assert bb.stem[6].training  # layer3, degele
    assert bb.layer4.training
    # bn1 (stem[1]) est en amont de layer3 : ses activations en entree n'ont pas
    # change, donc sa BatchNorm doit rester figee sur les stats ImageNet plutot
    # que suivre la nouvelle distribution. Regle : la BN d'un bloc ne suit les
    # donnees que si CE bloc est lui-meme entraine, pas parce qu'il est en amont
    # d'un bloc qui l'est.
    bn1 = bb.stem[1]
    assert not bn1.training
    running_mean_before = bn1.running_mean.clone()
    for _ in range(3):
        bb(torch.randn(1, 3, 64, 64))
    assert torch.equal(bn1.running_mean, running_mean_before)


def test_backbone_shapes_follow_the_image_size():
    cfg = _small_cfg()
    fine, coarse = BackbonePretrained(freeze=True)(torch.randn(2, 3, cfg.img_size, cfg.img_size))
    assert fine.shape == (2, 256, 2 * cfg.s, 2 * cfg.s)
    assert coarse.shape == (2, 512, cfg.s, cfg.s)
