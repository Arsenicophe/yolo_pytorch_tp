import torch

from config import S, B, C
from yolo.nms import filter_boxes, nms, yolo_eval


def test_filter_boxes():
    boxes = torch.tensor([[0., 0., 1., 1.], [0., 0., 1., 1.], [0., 0., 1., 1.]])
    confidence = torch.tensor([[0.9], [0.9], [0.1]])
    class_probs = torch.tensor([[0.9], [0.1], [0.9]])  # C = 1
    scores, kept, classes = filter_boxes(boxes, confidence, class_probs, threshold=0.5)
    # scores = [0.81, 0.09, 0.09] -> seule la 1ere passe
    assert kept.shape == (1, 4)
    assert torch.allclose(scores, torch.tensor([0.81]), atol=1e-6)
    assert classes.tolist() == [0]


def test_nms_suppresses_overlap():
    boxes = torch.tensor([
        [0., 0., 10., 10.],    # score 0.9
        [1., 1., 11., 11.],    # recouvre bcp la 1ere -> supprimee
        [20., 20., 30., 30.],  # separee -> gardee
    ])
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, iou_threshold=0.5, max_boxes=10)
    assert keep.tolist() == [0, 2]


def test_yolo_eval_runs():
    pred = torch.randn(1, B * (5 + C), S, S)
    scores, boxes, classes = yolo_eval(pred, image_shape=(720, 1280),
                                       score_threshold=0.0, iou_threshold=0.5)
    assert boxes.dim() == 2 and boxes.shape[1] == 4
    assert len(scores) == len(boxes) == len(classes)
    assert torch.isfinite(boxes).all()
