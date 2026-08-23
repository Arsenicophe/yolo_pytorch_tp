import torch

from config import S, B, C, ANCHORS
from yolo.decode import decode_predictions


def test_decode_shapes():
    pred = torch.zeros(2, B * (5 + C), S, S)
    boxes, conf, cls = decode_predictions(pred)
    assert boxes.shape == (2, S, S, B, 4)
    assert conf.shape == (2, S, S, B, 1)
    assert cls.shape == (2, S, S, B, C)


def test_decode_zero_input_values():
    # raw = 0 -> sigmoid(0)=0.5, exp(0)=1
    pred = torch.zeros(1, B * (5 + C), S, S)
    boxes, conf, cls = decode_predictions(pred)

    # cellule (i=0, j=0), anchor 0 : cx = (0.5 + 0)/S ; w = anchor_w * 1 / S
    assert torch.allclose(boxes[0, 0, 0, 0, 0], torch.tensor(0.5 / S), atol=1e-5)
    assert torch.allclose(boxes[0, 0, 0, 0, 1], torch.tensor(0.5 / S), atol=1e-5)
    assert torch.allclose(boxes[0, 0, 0, 0, 2], ANCHORS[0, 0] / S, atol=1e-5)
    assert torch.allclose(boxes[0, 0, 0, 0, 3], ANCHORS[0, 1] / S, atol=1e-5)

    # cellule (i=1, j=2) -> cx=(0.5+2)/S, cy=(0.5+1)/S
    assert torch.allclose(boxes[0, 1, 2, 0, 0], torch.tensor(2.5 / S), atol=1e-5)
    assert torch.allclose(boxes[0, 1, 2, 0, 1], torch.tensor(1.5 / S), atol=1e-5)

    assert torch.allclose(conf, torch.full_like(conf, 0.5), atol=1e-5)
    # logits de classe tous a 0 -> softmax uniforme sur les C classes
    assert torch.allclose(cls, torch.full_like(cls, 1.0 / C), atol=1e-5)
