import pytest
import torch

from config import Config
from yolo.loss import YoloLoss


def _target_with_one_box(cfg: Config, i: int = 6, j: int = 6, a: int = 1) -> torch.Tensor:
    target = torch.zeros(2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    target[0, i, j, a, 0:2] = torch.tensor([0.5, 0.5])
    target[0, i, j, a, 2:4] = torch.tensor([2.6, 2.6])
    target[0, i, j, a, 4] = 1.0
    target[0, i, j, a, 5 + 3] = 1.0
    return target


def test_loss_is_scalar_with_grad():
    cfg = Config()
    pred = torch.randn(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s, requires_grad=True)
    total, terms = YoloLoss(cfg)(pred, _target_with_one_box(cfg))

    assert total.dim() == 0 and total.item() >= 0
    total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_terms_sum_to_total():
    cfg = Config()
    pred = torch.randn(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    total, terms = YoloLoss(cfg)(pred, _target_with_one_box(cfg))

    assert set(terms) == {"coord", "obj", "noobj", "class"}
    assert sum(terms.values()) == pytest.approx(total.item(), rel=1e-5)


def test_objectness_target_is_the_iou_not_one():
    """Une prediction parfaite doit viser une confiance de 1 ; une prediction
    decalee doit viser l'IoU obtenue, donc produire une loss obj differente."""
    cfg = Config(lambda_coord=0.0, lambda_noobj=0.0, lambda_class=0.0)
    target = _target_with_one_box(cfg)
    i, j, a = 6, 6, 1

    perfect = torch.zeros(2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    perfect[0, i, j, a, 0:2] = 0.0                      # sigmoid(0) = 0.5 = cible
    anchor = cfg.anchors_tensor()[a]
    perfect[0, i, j, a, 2:4] = torch.log(torch.tensor([2.6, 2.6]) / anchor)
    perfect[0, i, j, a, 4] = 8.0                        # sigmoid ~ 1

    shifted = perfect.clone()
    shifted[0, i, j, a, 0:2] = 2.0                      # centre decale

    loss_perfect, _ = YoloLoss(cfg)(perfect, target)
    loss_shifted, _ = YoloLoss(cfg)(shifted, target)
    assert loss_shifted.item() > loss_perfect.item()
    assert loss_perfect.item() < 0.05                   # cible IoU ~ 1, logit 8


def test_ignore_mask_excludes_a_good_neighbour_from_noobj():
    """Un anchor non responsable qui recouvre bien l'objet n'est pas puni."""
    cfg = Config(lambda_coord=0.0, lambda_obj=0.0, lambda_class=0.0, ignore_iou=0.6)
    target = _target_with_one_box(cfg)
    i, j, a, neighbour = 6, 6, 1, 2

    pred = torch.zeros(2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    pred[..., 4] = 6.0  # tout le monde tres confiant -> noobj eleve partout
    with_ignore = YoloLoss(cfg)(pred, target)[1]["noobj"]

    without_ignore = YoloLoss(Config(lambda_coord=0.0, lambda_obj=0.0,
                                     lambda_class=0.0, ignore_iou=1.0))(pred, target)[1]["noobj"]
    assert with_ignore < without_ignore


def test_no_object_gives_only_a_noobj_term():
    cfg = Config()
    pred = torch.randn(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    target = torch.zeros(1, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    total, terms = YoloLoss(cfg)(pred, target)

    assert terms["coord"] == 0.0 and terms["obj"] == 0.0 and terms["class"] == 0.0
    assert terms["noobj"] > 0.0
    assert total.item() == pytest.approx(terms["noobj"], rel=1e-5)


def test_objectness_target_does_not_leak_gradient_into_boxes():
    """La cible IoU doit etre detachee : sinon le reseau baisse sa loss en
    degradant ses boites pour faire baisser sa propre cible."""
    cfg = Config(lambda_coord=0.0, lambda_noobj=0.0, lambda_class=0.0)
    pred = torch.zeros(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s, requires_grad=True)
    total, _ = YoloLoss(cfg)(pred, _target_with_one_box(cfg))
    total.backward()

    reshaped = pred.grad.view(2, cfg.b, 5 + cfg.c, cfg.s, cfg.s)
    assert reshaped[:, :, 0:4].abs().sum().item() == 0.0  # aucun gradient sur tx..th
