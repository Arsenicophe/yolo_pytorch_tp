import torch

from config import Config
from yolo.decode import decode_predictions, reshape_output


def test_decode_shapes():
    cfg = Config()
    pred = torch.zeros(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    boxes, conf, cls = decode_predictions(pred, cfg)
    assert boxes.shape == (2, cfg.s, cfg.s, cfg.b, 4)
    assert conf.shape == (2, cfg.s, cfg.s, cfg.b, 1)
    assert cls.shape == (2, cfg.s, cfg.s, cfg.b, cfg.c)


def test_decode_zero_input_values():
    cfg = Config()
    # raw = 0 -> sigmoid(0)=0.5, exp(0)=1
    pred = torch.zeros(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    boxes, conf, cls = decode_predictions(pred, cfg)
    anchors = cfg.anchors_tensor()

    # cellule (i=0, j=0), anchor 0 : cx = (0.5 + 0)/S ; w = anchor_w * 1 / S
    assert torch.allclose(boxes[0, 0, 0, 0, 0], torch.tensor(0.5 / cfg.s), atol=1e-5)
    assert torch.allclose(boxes[0, 0, 0, 0, 1], torch.tensor(0.5 / cfg.s), atol=1e-5)
    assert torch.allclose(boxes[0, 0, 0, 0, 2], anchors[0, 0] / cfg.s, atol=1e-5)
    assert torch.allclose(boxes[0, 0, 0, 0, 3], anchors[0, 1] / cfg.s, atol=1e-5)

    # cellule (i=1, j=2) -> cx=(0.5+2)/S, cy=(0.5+1)/S
    assert torch.allclose(boxes[0, 1, 2, 0, 0], torch.tensor(2.5 / cfg.s), atol=1e-5)
    assert torch.allclose(boxes[0, 1, 2, 0, 1], torch.tensor(1.5 / cfg.s), atol=1e-5)

    assert torch.allclose(conf, torch.full_like(conf, 0.5), atol=1e-5)
    # logits de classe tous a 0 -> softmax uniforme sur les C classes
    assert torch.allclose(cls, torch.full_like(cls, 1.0 / cfg.c), atol=1e-5)


def test_decode_places_box_in_its_own_cell():
    cfg = Config()
    pred = torch.zeros(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    boxes, conf, probs = decode_predictions(pred, cfg)

    # tx = ty = 0 -> sigmoid = 0.5 -> centre au milieu de la cellule (i, j)
    i, j, a = 3, 5, 2
    cx, cy = boxes[0, i, j, a, 0], boxes[0, i, j, a, 1]
    assert torch.allclose(cx, torch.tensor((j + 0.5) / cfg.s))
    assert torch.allclose(cy, torch.tensor((i + 0.5) / cfg.s))

    # tw = th = 0 -> w = anchor / S
    anchor = cfg.anchors_tensor()[a]
    assert torch.allclose(boxes[0, i, j, a, 2], anchor[0] / cfg.s)
    assert torch.allclose(boxes[0, i, j, a, 3], anchor[1] / cfg.s)

    assert torch.allclose(conf, torch.full_like(conf, 0.5))
    assert torch.allclose(probs.sum(-1), torch.ones(1, cfg.s, cfg.s, cfg.b))


def test_reshape_output_roundtrip():
    cfg = Config()
    n_attr = 5 + cfg.c
    pred = torch.arange(n_attr * cfg.b * cfg.s * cfg.s).float()
    pred = pred.reshape(1, cfg.b * n_attr, cfg.s, cfg.s)
    out = reshape_output(pred, cfg)
    assert out.shape == (1, cfg.s, cfg.s, cfg.b, n_attr)
    # canal c <-> (anchor c // n_attr, attribut c % n_attr), a la cellule (i, j)
    assert out[0, 2, 7, 3, 4] == pred[0, 3 * n_attr + 4, 2, 7]


def test_decode_accepts_already_reshaped_input():
    cfg = Config()
    pred = torch.randn(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    a = decode_predictions(pred, cfg)[0]
    b = decode_predictions(reshape_output(pred, cfg), cfg)[0]
    assert torch.allclose(a, b)
