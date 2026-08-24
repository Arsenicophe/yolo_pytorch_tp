import torch

from yolo.boxes import xywh_to_corners, corners_to_xywh, box_iou, box_iou_pairwise, wh_iou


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


def test_box_iou_broadcasts_leading_dims():
    a = torch.tensor([[0., 0., 2., 2.], [0., 0., 1., 1.]])
    b = torch.tensor([[0., 0., 2., 2.]])
    flat = box_iou(a, b)
    assert flat.shape == (2, 1)
    assert torch.allclose(flat[:, 0], torch.tensor([1.0, 0.25]))

    batched = box_iou(a.expand(3, 2, 4), b.expand(3, 1, 4))
    assert batched.shape == (3, 2, 1)
    assert torch.allclose(batched[0], flat)


def test_box_iou_pairwise_elementwise():
    a = torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]])
    b = torch.tensor([[0., 0., 2., 2.], [1., 1., 3., 3.]])
    iou = box_iou_pairwise(a, b)
    assert iou.shape == (2,)
    # 2e paire : intersection 1x1, union 4+4-1 = 7
    assert torch.allclose(iou, torch.tensor([1.0, 1.0 / 7.0]))


def test_box_iou_pairwise_keeps_shape():
    # xywh_to_corners garantit x2 > x1. torch.rand() brut produirait des boites
    # inversees, donc d'aire nulle apres clamp, dont l'auto-IoU vaut 0/0 et non 1.
    a = xywh_to_corners(torch.rand(2, 4, 4, 3, 4) + 1.0)
    assert box_iou_pairwise(a, a).shape == (2, 4, 4, 3)
    assert torch.allclose(box_iou_pairwise(a, a), torch.ones(2, 4, 4, 3), atol=1e-5)


def test_disjoint_boxes_give_zero():
    a = torch.tensor([[0., 0., 1., 1.]])
    b = torch.tensor([[5., 5., 6., 6.]])
    assert box_iou(a, b).item() == 0.0
    assert box_iou_pairwise(a, b).item() == 0.0


def test_degenerate_boxes_never_score_one():
    """Deux boites d'aire nulle a des endroits differents ne se recouvrent pas.

    Renvoyer 1.0 sur une union nulle recompenserait le reseau pour avoir
    effondre ses boites : dans la loss, la cible d'objectness vaut l'IoU, donc
    une boite d'aire nulle obtiendrait la confiance maximale.
    """
    a = torch.tensor([[0., 0., 0., 0.]])
    b = torch.tensor([[5., 5., 5., 5.]])
    assert box_iou(a, b).item() == 0.0
    assert box_iou_pairwise(a, b).item() == 0.0
