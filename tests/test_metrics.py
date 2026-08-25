import numpy as np
import pytest
import torch

from config import Config
from engine.metrics import (Detections, GroundTruth, MeanAveragePrecision,
                            average_precision, labels_to_ground_truth,
                            match_detections)

CFG = Config(classes=("car", "truck"))


def _box(x: float, y: float, size: float = 0.1) -> list[float]:
    return [x, y, x + size, y + size]


def test_perfect_detector_scores_one():
    metric = MeanAveragePrecision(CFG)
    metric.update(
        [Detections(torch.tensor([_box(0.1, 0.1), _box(0.5, 0.5)]),
                    torch.tensor([0.9, 0.8]), torch.tensor([0, 1]))],
        [GroundTruth(torch.tensor([_box(0.1, 0.1), _box(0.5, 0.5)]),
                     torch.tensor([0, 1]))],
    )
    out = metric.compute()
    assert out[metric.map_key] == pytest.approx(1.0)
    assert out["AP/car"] == pytest.approx(1.0)
    assert out["n_gt/car"] == 1


def test_a_false_positive_lowers_precision_and_ap():
    metric = MeanAveragePrecision(CFG)
    metric.update(
        [Detections(torch.tensor([_box(0.1, 0.1), _box(0.8, 0.8)]),
                    torch.tensor([0.9, 0.85]), torch.tensor([0, 0]))],
        [GroundTruth(torch.tensor([_box(0.1, 0.1)]), torch.tensor([0]))],
    )
    out = metric.compute()
    assert out["AP/car"] == pytest.approx(1.0)   # le vrai positif est le mieux note
    assert out["precision"] == pytest.approx(0.5)
    assert out["recall"] == pytest.approx(1.0)


def test_a_missed_object_lowers_recall():
    metric = MeanAveragePrecision(CFG)
    metric.update(
        [Detections(torch.tensor([_box(0.1, 0.1)]), torch.tensor([0.9]), torch.tensor([0]))],
        [GroundTruth(torch.tensor([_box(0.1, 0.1), _box(0.6, 0.6)]), torch.tensor([0, 0]))],
    )
    out = metric.compute()
    assert out["recall"] == pytest.approx(0.5)
    assert out["AP/car"] == pytest.approx(0.5)


def test_score_order_changes_the_ap():
    """Un faux positif mieux note qu'un vrai positif abaisse l'AP."""
    truths = [GroundTruth(torch.tensor([_box(0.1, 0.1)]), torch.tensor([0]))]
    boxes = torch.tensor([_box(0.1, 0.1), _box(0.8, 0.8)])

    good = MeanAveragePrecision(CFG)
    good.update([Detections(boxes, torch.tensor([0.9, 0.1]), torch.tensor([0, 0]))], truths)

    bad = MeanAveragePrecision(CFG)
    bad.update([Detections(boxes, torch.tensor([0.1, 0.9]), torch.tensor([0, 0]))], truths)

    assert bad.compute()["AP/car"] < good.compute()["AP/car"]


def test_two_detections_on_one_object_give_one_tp_and_one_fp():
    tp = match_detections(
        torch.tensor([_box(0.1, 0.1), _box(0.105, 0.105)]),
        torch.tensor([0.9, 0.8]),
        torch.tensor([_box(0.1, 0.1)]),
        iou_threshold=0.5,
    )
    assert tp.tolist() == [1, 0]


def test_a_class_without_ground_truth_is_excluded_from_the_mean():
    """Sinon elle compterait 0 et ecraserait la mAP."""
    metric = MeanAveragePrecision(CFG)
    metric.update(
        [Detections(torch.tensor([_box(0.1, 0.1)]), torch.tensor([0.9]), torch.tensor([0]))],
        [GroundTruth(torch.tensor([_box(0.1, 0.1)]), torch.tensor([0]))],
    )
    out = metric.compute()
    assert out["n_gt/truck"] == 0
    assert np.isnan(out["AP/truck"])
    assert out[metric.map_key] == pytest.approx(1.0)  # moyenne sur car seulement


def test_average_precision_on_a_hand_computed_case():
    # 4 detections triees par score : TP, FP, TP, FP ; 3 objets a trouver
    # rappels 1/3, 1/3, 2/3, 2/3 ; precisions 1, 1/2, 2/3, 1/2
    # enveloppe decroissante : 1, 2/3, 2/3, 1/2
    # AP = 1/3 * 1 + 1/3 * 2/3 = 0.5555...
    tp = np.array([1, 0, 1, 0])
    assert average_precision(tp, n_gt=3) == pytest.approx(5 / 9, rel=1e-6)


def test_average_precision_without_ground_truth_is_nan():
    assert np.isnan(average_precision(np.array([0, 0]), n_gt=0))


def test_empty_predictions_give_zero_not_a_crash():
    metric = MeanAveragePrecision(CFG)
    metric.update(
        [Detections(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long))],
        [GroundTruth(torch.tensor([_box(0.1, 0.1)]), torch.tensor([0]))],
    )
    out = metric.compute()
    assert out["AP/car"] == 0.0 and out["recall"] == 0.0


def test_labels_to_ground_truth_converts_to_corners():
    gt = labels_to_ground_truth(torch.tensor([[1.0, 0.5, 0.5, 0.2, 0.4]]))
    assert gt.classes.tolist() == [1]
    assert torch.allclose(gt.boxes, torch.tensor([[0.4, 0.3, 0.6, 0.7]]), atol=1e-6)
