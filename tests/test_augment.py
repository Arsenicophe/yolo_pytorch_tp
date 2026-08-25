import random

import numpy as np
import pytest
import torch
from PIL import Image

from config import Config
from data.dataset import augment_sample


def _image() -> Image.Image:
    # moitie gauche noire, moitie droite blanche : le flip est visible
    array = np.zeros((32, 32, 3), dtype=np.uint8)
    array[:, 16:] = 255
    return Image.fromarray(array)


class _AlwaysFlip(random.Random):
    def random(self) -> float:
        return 0.0      # toujours < hflip

    def uniform(self, a: float, b: float) -> float:
        return 1.0      # jitter neutre


class _NeverFlip(random.Random):
    def random(self) -> float:
        return 1.0      # jamais < hflip


def test_hflip_mirrors_image_and_boxes():
    cfg = Config(hflip=0.5, color_jitter=0.0)
    labels = torch.tensor([[3.0, 0.25, 0.40, 0.10, 0.20]])

    image, flipped = augment_sample(_image(), labels, cfg, _AlwaysFlip())

    assert flipped[0, 1].item() == pytest.approx(0.75)    # cx -> 1 - cx
    assert flipped[0, 0].item() == 3.0                    # classe inchangee
    assert torch.allclose(flipped[0, 2:], labels[0, 2:])  # cy, w, h inchanges
    assert np.asarray(image)[0, 0, 0] == 255              # le noir est passe a droite


def test_no_flip_leaves_everything_alone():
    cfg = Config(hflip=0.5, color_jitter=0.0)
    labels = torch.tensor([[3.0, 0.25, 0.40, 0.10, 0.20]])
    image, out = augment_sample(_image(), labels, cfg, _NeverFlip())
    assert torch.equal(out, labels)
    assert np.array_equal(np.asarray(image), np.asarray(_image()))


def test_color_jitter_never_touches_boxes():
    cfg = Config(hflip=0.0, color_jitter=0.4)
    labels = torch.tensor([[1.0, 0.3, 0.3, 0.2, 0.2], [2.0, 0.7, 0.7, 0.1, 0.1]])
    rng = random.Random(0)
    image, out = augment_sample(_image(), labels, cfg, rng)
    assert torch.equal(out, labels)
    assert not np.array_equal(np.asarray(image), np.asarray(_image()))


def test_empty_labels_survive():
    cfg = Config(hflip=1.0, color_jitter=0.0)
    _, out = augment_sample(_image(), torch.zeros((0, 5)), cfg, _AlwaysFlip())
    assert out.shape == (0, 5)


def test_dataset_disables_augmentation_outside_train(tmp_path):
    from data.dataset import YoloDataset

    cfg = Config()
    for split in ("train", "val", "test"):
        images = tmp_path / "images" / split
        labels = tmp_path / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        _image().save(images / "000000.jpg")
        (labels / "000000.txt").write_text("1 0.5 0.5 0.2 0.2\n")

    assert YoloDataset("train", cfg, root=str(tmp_path)).augment is True
    assert YoloDataset("val", cfg, root=str(tmp_path)).augment is False
    assert YoloDataset("test", cfg, root=str(tmp_path)).augment is False
