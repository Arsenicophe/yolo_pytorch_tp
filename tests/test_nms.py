import torch

from config import Config
from yolo.nms import filter_boxes, nms, yolo_eval


def test_filter_boxes_keeps_only_scores_above_threshold():
    boxes = torch.tensor([[0., 0., 1., 1.]] * 3)
    confidence = torch.tensor([[0.9], [0.9], [0.1]])
    class_probs = torch.tensor([[0.9], [0.1], [0.9]])  # C = 1
    scores, kept, classes = filter_boxes(boxes, confidence, class_probs, threshold=0.5)
    # scores = [0.81, 0.09, 0.09] -> seule la 1ere passe
    assert kept.shape == (1, 4)
    assert torch.allclose(scores, torch.tensor([0.81]), atol=1e-6)
    assert classes.tolist() == [0]


def test_nms_suppresses_overlap_within_a_class():
    boxes = torch.tensor([
        [0., 0., 10., 10.],
        [1., 1., 11., 11.],    # recouvre bcp la 1ere -> supprimee
        [20., 20., 30., 30.],  # separee -> gardee
    ])
    scores = torch.tensor([0.9, 0.8, 0.7])
    classes = torch.zeros(3, dtype=torch.long)
    keep = nms(boxes, scores, classes, iou_threshold=0.5, max_boxes=10)
    assert keep.tolist() == [0, 2]


def test_nms_keeps_overlapping_boxes_of_different_classes():
    """Une voiture derriere un camion ne doit pas supprimer le camion."""
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 11., 11.]])
    scores = torch.tensor([0.9, 0.8])
    classes = torch.tensor([1, 10])  # car, truck
    keep = nms(boxes, scores, classes, iou_threshold=0.5, max_boxes=10)
    assert sorted(keep.tolist()) == [0, 1]


def test_nms_respects_max_boxes():
    boxes = torch.stack([torch.tensor([float(k) * 100, 0., float(k) * 100 + 10, 10.])
                         for k in range(10)])
    scores = torch.linspace(0.9, 0.1, 10)
    classes = torch.zeros(10, dtype=torch.long)
    assert len(nms(boxes, scores, classes, iou_threshold=0.5, max_boxes=3)) == 3


def test_yolo_eval_clamps_to_the_image():
    cfg = Config()
    pred = torch.randn(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    height, width = 512, 512
    scores, boxes, classes = yolo_eval(pred, cfg, (height, width), score_threshold=0.0)
    assert boxes.dim() == 2 and boxes.shape[1] == 4
    assert len(scores) == len(boxes) == len(classes)
    assert torch.isfinite(boxes).all()
    assert (boxes[:, [0, 2]] >= 0).all() and (boxes[:, [0, 2]] <= width).all()
    assert (boxes[:, [1, 3]] >= 0).all() and (boxes[:, [1, 3]] <= height).all()


def test_yolo_eval_requires_image_shape():
    cfg = Config()
    pred = torch.randn(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    try:
        yolo_eval(pred, cfg)
    except TypeError:
        return
    raise AssertionError("image_shape doit etre obligatoire")


def test_yolo_eval_does_not_mutate_its_input():
    cfg = Config()
    pred = torch.randn(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    before = pred.clone()
    yolo_eval(pred, cfg, (512, 512), score_threshold=0.0)
    assert torch.equal(pred, before)
