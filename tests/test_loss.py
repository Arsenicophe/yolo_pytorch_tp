#!/usr/bin/env python3
import torch

from config import S, B, C
from yolo.loss import YoloLoss


def test_loss_is_scalar_with_grad():
    pred = torch.randn(2, B * (5 + C), S, S, requires_grad=True)
    target = torch.zeros(2, S, S, B, 5 + C)
    target[0, 6, 6, 1, 4] = 1.0
    target[0, 6, 6, 1, 0:2] = torch.tensor([0.5, 0.5])
    target[0, 6, 6, 1, 2:4] = torch.tensor([2.6, 2.6])
    target[0, 6, 6, 1, 5] = 1.0

    loss = YoloLoss()(pred, target)
    assert loss.dim() == 0
    assert loss.item() >= 0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
