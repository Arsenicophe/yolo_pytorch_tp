import numpy as np
import pytest

from scripts.kmeans_anchors import avg_iou, kmeans_iou


def _three_clusters(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = np.array([[1.0, 1.0], [4.0, 4.0], [9.0, 9.0]])
    return np.concatenate([c + rng.normal(0, 0.05, (200, 2)) for c in centres])


def test_kmeans_recovers_known_clusters():
    anchors, score = kmeans_iou(_three_clusters(), k=3, seed=0)
    assert anchors.shape == (3, 2)
    # tries par aire croissante
    areas = anchors[:, 0] * anchors[:, 1]
    assert np.all(np.diff(areas) > 0)
    assert np.allclose(anchors, [[1.0, 1.0], [4.0, 4.0], [9.0, 9.0]], atol=0.1)
    assert score > 0.95


def test_kmeans_beats_arbitrary_anchors():
    boxes = _three_clusters()
    anchors, score = kmeans_iou(boxes, k=3, seed=0)
    arbitrary = np.array([[20.0, 0.5], [0.1, 30.0], [15.0, 15.0]])
    assert score > avg_iou(boxes, arbitrary)


def test_kmeans_is_deterministic():
    boxes = _three_clusters()
    a, sa = kmeans_iou(boxes, k=3, seed=7)
    b, sb = kmeans_iou(boxes, k=3, seed=7)
    assert np.array_equal(a, b) and sa == sb


def test_avg_iou_is_one_for_exact_anchors():
    boxes = np.array([[2.0, 3.0], [2.0, 3.0]])
    assert avg_iou(boxes, np.array([[2.0, 3.0]])) == pytest.approx(1.0)


def test_kmeans_rejects_k_larger_than_the_sample():
    with pytest.raises(ValueError, match="k=5"):
        kmeans_iou(np.ones((3, 2)), k=5, seed=0)
