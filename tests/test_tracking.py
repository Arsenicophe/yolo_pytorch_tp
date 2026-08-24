import csv
from pathlib import Path

import pytest
import torch
import yaml

from config import Config
from engine.tracking import Tracker


def test_run_dir_is_named_after_the_experiment(tmp_path):
    cfg = Config(name="exp", seed=3)
    with Tracker(cfg, out_dir=str(tmp_path)) as tracker:
        assert Path(tracker.run_dir).name == "exp_seed3"
        assert Path(tracker.run_dir).is_dir()


def test_resolved_config_is_written(tmp_path):
    cfg = Config(name="exp", lr=3e-4)
    with Tracker(cfg, out_dir=str(tmp_path)) as tracker:
        saved = yaml.safe_load((Path(tracker.run_dir) / "config.yaml").read_text())
    assert saved["lr"] == pytest.approx(3e-4)
    assert saved["s"] == cfg.s


def test_refuses_to_overwrite_an_existing_run(tmp_path):
    cfg = Config(name="exp")
    Tracker(cfg, out_dir=str(tmp_path)).close()
    (tmp_path / "exp_seed0" / "best.pt").write_text("x")

    with pytest.raises(FileExistsError, match="force"):
        Tracker(cfg, out_dir=str(tmp_path))

    Tracker(cfg, out_dir=str(tmp_path), force=True).close()  # explicite : autorise


def test_scalars_land_in_the_csv(tmp_path):
    cfg = Config(name="exp")
    with Tracker(cfg, out_dir=str(tmp_path)) as tracker:
        tracker.log_scalars(1, {"loss/train/total": 3.0, "metrics/mAP@0.5": 0.1})
        tracker.log_scalars(2, {"loss/train/total": 2.0, "metrics/mAP@0.5": 0.2})

    rows = list(csv.DictReader((Path(tracker.run_dir) / "metrics.csv").open()))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert rows[1]["metrics/mAP@0.5"] == "0.2"


def test_csv_tolerates_a_new_column_appearing_later(tmp_path):
    cfg = Config(name="exp")
    with Tracker(cfg, out_dir=str(tmp_path)) as tracker:
        tracker.log_scalars(1, {"a": 1.0})
        tracker.log_scalars(2, {"a": 2.0, "b": 3.0})

    rows = list(csv.DictReader((Path(tracker.run_dir) / "metrics.csv").open()))
    assert rows[0]["b"] == ""
    assert rows[1]["b"] == "3.0"


def test_tensorboard_event_file_is_created(tmp_path):
    cfg = Config(name="exp")
    with Tracker(cfg, out_dir=str(tmp_path)) as tracker:
        tracker.log_scalars(1, {"loss/train/total": 1.0})
        tracker.log_images(1, "val", torch.rand(2, 3, 16, 16))
        tracker.log_hparams({"mAP@0.5": 0.3})

    assert list(Path(tracker.run_dir).glob("events.out.tfevents.*"))
