import torch

from yolo.boxes import xywh_to_corners, corners_to_xywh, box_iou, wh_iou


def test_xywh_to_corners():
    out = xywh_to_corners(torch.tensor([[0.5, 0.5, 0.2, 0.4]]))
    assert torch.allclose(out, torch.tensor([[0.4, 0.3, 0.6, 0.7]]), atol=1e-6)


def test_roundtrip():
    b = torch.tensor([[0.5, 0.5, 0.2, 0.4], [0.1, 0.2, 0.05, 0.1]])
    assert torch.allclose(corners_to_xywh(xywh_to_corners(b)), b, atol=1e-6)


def test_box_iou_identical_and_disjoint():
    a = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    b = torch.tensor([[0.0, 0.0, 2.0, 2.0], [5.0, 5.0, 6.0, 6.0]])
    iou = box_iou(a, b)
    assert iou.shape == (1, 2)
    assert torch.allclose(iou[0, 0], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(iou[0, 1], torch.tensor(0.0), atol=1e-6)


def test_box_iou_partial():
    a = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    b = torch.tensor([[1.0, 1.0, 3.0, 3.0]])
    # inter=1, union=7 -> 1/7
    assert torch.allclose(box_iou(a, b)[0, 0], torch.tensor(1.0 / 7.0), atol=1e-6)


def test_wh_iou():
    out = wh_iou(torch.tensor([[2.0, 2.0]]), torch.tensor([[2.0, 2.0], [1.0, 1.0]]))
    assert torch.allclose(out[0, 0], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(out[0, 1], torch.tensor(0.25), atol=1e-6)
    print("nice")
