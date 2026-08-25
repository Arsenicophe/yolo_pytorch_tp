import math
import os

import pytest
import torch

from config import Config
from engine.train import (build_optimizer, build_scheduler,
                          checkpoint_decision, maybe_unfreeze,
                          seed_everything, step_scheduler)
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


def test_step_scheduler_survives_a_plateau_epoch_without_evaluation():
    """Regression : sur une epoch sans eval (eval_every > 1), `val` est {} et un
    scheduler pilote par metrique ne doit ni retomber sur `.step()` sans argument
    (ReduceLROnPlateau leve alors) ni bouger."""
    cfg = Config(**SMALL, scheduler="plateau")
    scheduler, on_metric = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))
    lr_before = scheduler.optimizer.param_groups[0]["lr"]

    step_scheduler(scheduler, on_metric, {})  # ne doit pas lever

    assert scheduler.optimizer.param_groups[0]["lr"] == pytest.approx(lr_before)


def test_step_scheduler_steps_a_plateau_scheduler_on_an_evaluation_epoch():
    cfg = Config(**SMALL, scheduler="plateau")
    scheduler, on_metric = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))
    step_scheduler(scheduler, on_metric, {"mAP@0.5": 0.3})  # ne doit pas lever


def test_step_scheduler_steps_an_epoch_driven_scheduler_regardless_of_val():
    cfg = Config(**SMALL, scheduler="cosine", warmup_epochs=0, epochs=10)
    scheduler, on_metric = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))
    lr_before = scheduler.optimizer.param_groups[0]["lr"]

    step_scheduler(scheduler, on_metric, {})

    assert scheduler.optimizer.param_groups[0]["lr"] != pytest.approx(lr_before)


def test_checkpoint_decision_writes_the_first_checkpoint_even_with_a_nan_score(tmp_path):
    """Regression : MeanAveragePrecision.compute() peut retourner nan (aucun ground
    truth dans la tranche evaluee) ; nan > best_map est toujours faux, donc sans
    garde-fou aucun checkpoint ne serait jamais ecrit et le rechargement final de
    best.pt leverait FileNotFoundError."""
    ckpt_path = os.path.join(tmp_path, "best.pt")

    save, best_map = checkpoint_decision(math.nan, -1.0, ckpt_path)

    assert save is True
    assert best_map == -1.0  # nan n'ameliore jamais best_map


def test_checkpoint_decision_does_not_resave_a_nan_score_once_a_checkpoint_exists(tmp_path):
    ckpt_path = os.path.join(tmp_path, "best.pt")
    open(ckpt_path, "w").close()

    save, best_map = checkpoint_decision(math.nan, 0.4, ckpt_path)

    assert save is False
    assert best_map == 0.4


def test_checkpoint_decision_saves_and_updates_best_map_on_improvement(tmp_path):
    ckpt_path = os.path.join(tmp_path, "best.pt")
    open(ckpt_path, "w").close()

    save, best_map = checkpoint_decision(0.7, 0.4, ckpt_path)

    assert save is True
    assert best_map == 0.7


def test_checkpoint_decision_skips_a_non_improving_score(tmp_path):
    ckpt_path = os.path.join(tmp_path, "best.pt")
    open(ckpt_path, "w").close()

    save, best_map = checkpoint_decision(0.2, 0.4, ckpt_path)

    assert save is False
    assert best_map == 0.4


def test_cosine_scheduler_preserves_the_backbone_head_lr_ratio():
    """Regression : CosineAnnealingLR partage un eta_min scalaire entre groupes,
    ce qui fait deriver le ratio backbone/tete vers 1. Le LambdaLR multiplicatif
    doit le garder constant sur tout le schedule."""
    mult = 0.1
    cfg = Config(**SMALL, scheduler="cosine", warmup_epochs=0, epochs=12,
                lr=1e-2, lr_min=1e-4, backbone_lr_mult=mult)
    scheduler, _ = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))

    for _ in range(cfg.epochs):
        by_name = {g["name"]: g["lr"] for g in scheduler.optimizer.param_groups}
        assert by_name["backbone"] / by_name["head"] == pytest.approx(mult, rel=1e-6)
        scheduler.step()
