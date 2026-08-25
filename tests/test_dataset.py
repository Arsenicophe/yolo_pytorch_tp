import torch

from config import Config
from data.dataset import build_targets, yolo_collate


def test_build_targets_encodes_one_box():
    cfg = Config()
    s = cfg.s
    # boite de 0.2 x 0.2 centree : en unites de grille 0.2*16 = 3.2
    labels = torch.tensor([[1.0, 0.5, 0.5, 0.2, 0.2]])
    target = build_targets(labels, cfg)

    i = j = int(0.5 * s)
    a = int(target[i, j, :, 4].argmax())

    # S=16 est pair : un centre a 0.5 tombe pile sur la frontiere de cellule,
    # donc l'offset dans la cellule (colonne j=int(0.5*S)) est 0.0, pas 0.5
    assert torch.allclose(target[i, j, a, 0:2], torch.tensor([0.0, 0.0]), atol=1e-5)
    assert torch.allclose(target[i, j, a, 2:4], torch.tensor([0.2 * s, 0.2 * s]), atol=1e-5)
    assert target[i, j, a, 4].item() == 1.0
    # one-hot sur la classe 1, et rien ailleurs
    assert target[i, j, a, 5 + 1].item() == 1.0
    assert target[i, j, a, 5:].sum().item() == 1.0


def test_build_targets_is_empty_without_labels():
    cfg = Config()
    target = build_targets(torch.zeros((0, 5)), cfg)
    assert target.shape == (cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    assert target.sum().item() == 0.0


def test_build_targets_falls_back_to_the_next_free_anchor():
    """Trois boites identiques dans la meme cellule doivent occuper 3 anchors."""
    cfg = Config()
    labels = torch.tensor([[0.0, 0.5, 0.5, 0.05, 0.10]] * 3)
    target = build_targets(labels, cfg)

    i = j = int(0.5 * cfg.s)
    assert target[i, j, :, 4].sum().item() == 3.0
    assert target[..., 4].sum().item() == 3.0  # aucune ailleurs


def test_build_targets_drops_only_when_every_anchor_is_taken():
    cfg = Config()
    labels = torch.tensor([[0.0, 0.5, 0.5, 0.05, 0.10]] * (cfg.b + 2))
    target = build_targets(labels, cfg)
    assert target[..., 4].sum().item() == cfg.b


def test_build_targets_clamps_a_box_on_the_border():
    cfg = Config()
    target = build_targets(torch.tensor([[0.0, 1.0, 1.0, 0.1, 0.1]]), cfg)
    assert target[cfg.s - 1, cfg.s - 1, :, 4].sum().item() == 1.0


def test_yolo_collate_keeps_variable_length_labels():
    cfg = Config()
    batch = [
        (torch.zeros(3, 8, 8), torch.zeros(cfg.s, cfg.s, cfg.b, 5 + cfg.c), torch.zeros(2, 5)),
        (torch.zeros(3, 8, 8), torch.zeros(cfg.s, cfg.s, cfg.b, 5 + cfg.c), torch.zeros(5, 5)),
    ]
    images, targets, labels = yolo_collate(batch)
    assert images.shape == (2, 3, 8, 8)
    assert targets.shape == (2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    assert isinstance(labels, list) and [len(x) for x in labels] == [2, 5]
