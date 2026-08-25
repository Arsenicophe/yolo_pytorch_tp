import pytest
import torch

from config import Config


def test_defaults_match_spec():
    cfg = Config()
    assert (cfg.img_size, cfg.s, cfg.b, cfg.c) == (512, 16, 5, 11)
    assert cfg.anchors[0] == (0.42, 0.88)
    assert cfg.max_boxes == 50 and cfg.eval_max_boxes == 100
    assert cfg.eval_score_threshold == 0.001


def test_anchors_tensor_shape_and_cache():
    cfg = Config()
    a = cfg.anchors_tensor()
    assert a.shape == (cfg.b, 2) and a.dtype == torch.float32
    assert a is cfg.anchors_tensor()  # memoise : meme objet


def test_frozen():
    with pytest.raises(Exception):
        Config().lr = 1.0


@pytest.mark.parametrize("kwargs, msg", [
    ({"img_size": 500}, "img_size"),          # 500 // 32 == 15 != s
    ({"anchors": ((1.0, 1.0),)}, "anchors"),  # len != b
    ({"anchors": ((0.0, 1.0),) * 5}, "anchors"),
    ({"scheduler": "magic"}, "scheduler"),
    ({"hflip": 1.5}, "hflip"),
    ({"classes": ("car", "car")}, "classes"),
    ({"classes": ()}, "classes"),
    ({"eval_every": 0}, "eval_every"),
    ({"log_images_every": 0}, "log_images_every"),
])
def test_validation_rejects(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        Config(**kwargs)


def test_yaml_extends_and_override(tmp_path):
    (tmp_path / "base.yaml").write_text("name: base\nlr: 0.001\nepochs: 10\n")
    (tmp_path / "exp.yaml").write_text("extends: base.yaml\nname: exp\nlr: 0.0003\n")

    cfg = Config.from_yaml(tmp_path / "exp.yaml")
    assert (cfg.name, cfg.lr, cfg.epochs) == ("exp", 0.0003, 10)

    cfg = Config.from_yaml(tmp_path / "exp.yaml", ["epochs=30", "scheduler=plateau"])
    assert (cfg.epochs, cfg.scheduler) == (30, "plateau")


def test_override_types():
    cfg = Config.from_yaml("configs/base.yaml",
                           ["freeze_backbone=false", "unfreeze_epoch=null", "lr=3e-4"])
    assert cfg.freeze_backbone is False
    assert cfg.unfreeze_epoch is None
    assert cfg.lr == pytest.approx(3e-4)


def test_unknown_key_is_an_error(tmp_path):
    (tmp_path / "bad.yaml").write_text("learning_rate: 0.1\n")
    with pytest.raises(ValueError, match="learning_rate"):
        Config.from_yaml(tmp_path / "bad.yaml")
    with pytest.raises(ValueError, match="lrr"):
        Config.from_yaml("configs/base.yaml", ["lrr=0.1"])


def test_extends_cycle_detected(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        Config.from_yaml(tmp_path / "a.yaml")


def test_yaml_roundtrip(tmp_path):
    cfg = Config(name="rt", lr=7e-4, epochs=3)
    cfg.to_yaml(tmp_path / "out.yaml")
    assert Config.from_yaml(tmp_path / "out.yaml") == cfg


def test_base_yaml_loads():
    assert Config.from_yaml("configs/base.yaml") == Config()
