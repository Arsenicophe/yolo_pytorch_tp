"""Test capstone : si TOUT est correct (modele + loss + cible), le reseau doit
pouvoir sur-apprendre un mini-batch fixe -> la loss chute nettement.

Un peu lent (entrainement reel sur CPU). Lance seul si besoin :
    pytest -q tests/test_overfit.py
"""

import torch

from config import IMG_SIZE, S, B, C
from data.dataset import build_targets
from model.backbone import Backbone
from model.detector import TinyYOLO
from yolo.loss import YoloLoss


def test_overfit_one_batch():
    torch.manual_seed(0)
    images = torch.rand(2, 3, IMG_SIZE, IMG_SIZE)
    targets = torch.stack([
        build_targets(torch.tensor([[0.0, 0.5, 0.5, 0.2, 0.2]])),
        build_targets(torch.tensor([[0.0, 0.3, 0.7, 0.1, 0.15]])),
    ])

    model = TinyYOLO(backbone=Backbone())  # scratch : test hors-ligne
    criterion = YoloLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    first = None
    for step in range(120):
        opt.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # stabilise le reseau profond
        opt.step()
        if step == 0:
            first = loss.item()
    last = loss.item()

    assert last < 0.5 * first, f"la loss n'a pas assez baisse : {first:.3f} -> {last:.3f}"
