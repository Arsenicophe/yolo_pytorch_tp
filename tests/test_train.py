import pytest
import torch

from config import Config
from engine.train import (build_optimizer, build_scheduler, maybe_unfreeze,
                          seed_everything)
from model.detector import TinyYOLO

SMALL = dict(img_size=64, s=2)


def test_seed_everything_makes_runs_reproducible():
    seed_everything(0)
    a = torch.randn(5)
    seed_everything(0)
    assert torch.equal(a, torch.randn(5))


def test_optimizer_has_two_groups_with_the_right_ratio():
    cfg = Config(**SMALL, lr=1e-3, backbone_lr_mult=0.1)
    groups = build_optimizer(TinyYOLO(cfg), cfg).param_groups

    assert len(groups) == 2
    by_name = {g["name"]: g for g in groups}
    assert by_name["head"]["lr"] == pytest.approx(1e-3)
    assert by_name["backbone"]["lr"] == pytest.approx(1e-4)


def test_maybe_unfreeze_fires_once_at_the_right_epoch():
    cfg = Config(**SMALL, unfreeze_epoch=3)
    model = TinyYOLO(cfg)

    assert maybe_unfreeze(model, cfg, epoch=2) is False
    assert all(not p.requires_grad for p in model.backbone.layer4.parameters())

    assert maybe_unfreeze(model, cfg, epoch=3) is True
    assert all(p.requires_grad for p in model.backbone.layer4.parameters())

    assert maybe_unfreeze(model, cfg, epoch=4) is False  # deja fait


def test_maybe_unfreeze_never_fires_when_disabled():
    cfg = Config(**SMALL, unfreeze_epoch=None)
    model = TinyYOLO(cfg)
    assert not any(maybe_unfreeze(model, cfg, e) for e in range(1, 10))


def test_cosine_scheduler_warms_up_then_decays():
    cfg = Config(**SMALL, scheduler="cosine", warmup_epochs=2, epochs=10, lr=1e-3)
    optimizer = build_optimizer(TinyYOLO(cfg), cfg)
    scheduler, on_metric = build_scheduler(cfg, optimizer)

    assert on_metric is False
    seen = []
    for _ in range(cfg.epochs):
        seen.append(optimizer.param_groups[0]["lr"])
        scheduler.step()

    assert seen[0] < seen[2]                # warmup : le LR monte
    assert seen[2] == pytest.approx(1e-3, rel=1e-3)
    assert seen[-1] < seen[2]               # puis decroit


def test_plateau_scheduler_is_driven_by_a_metric():
    cfg = Config(**SMALL, scheduler="plateau")
    scheduler, on_metric = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))
    assert on_metric is True
    scheduler.step(0.3)  # accepte une metrique, ne leve pas


def test_scheduler_none_returns_nothing():
    cfg = Config(**SMALL, scheduler="none")
    scheduler, on_metric = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))
    assert scheduler is None and on_metric is False
