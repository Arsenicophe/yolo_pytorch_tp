import json
from pathlib import Path

import pytest

from config import Config
from data.prepare_selfdriving import index_export, prepare, split_ids, variant

CLASSES = Config().classes


def _make_export(root: Path, n_ids: int = 60, both_variants: bool = True) -> Path:
    """Fabrique un export Roboflow miniature : <id>_jpg.rf.<hash>.{jpg,txt}."""
    from PIL import Image

    src = root / "export"
    src.mkdir(parents=True)
    (src / "_darknet.labels").write_text("\n".join(CLASSES))
    for k in range(n_ids):
        hashes = [f"aBcD{k:016d}"]                 # precise (base62)
        if both_variants:
            hashes.append(f"{k:032x}")             # quantized (32 hex minuscules)
        for h in hashes:
            # Concatenation manuelle : Path.with_suffix() coupe au DERNIER
            # point, or le hash n'en contient pas -> il se ferait amputer
            # ("...rf.aBcD...5" -> "...rf.jpg"), collisionnant les 2 variantes.
            stem_name = f"{k:012d}_jpg.rf.{h}"
            Image.new("RGB", (32, 32)).save(src / f"{stem_name}.jpg")
            (src / f"{stem_name}.txt").write_text(f"{k % len(CLASSES)} 0.5 0.5 0.2 0.2\n")
    return src


def test_variant_classifies_both_hash_families():
    assert variant("ab1076063f0d399f0954c1db42814ed3") == "quantized"
    assert variant("3GhxeHoZGlImsYgesa2l") == "precise"
    assert variant("AB1076063F0D399F0954C1DB42814ED3") == "precise"  # majuscules


def test_index_keeps_only_the_precise_variant(tmp_path):
    src = _make_export(tmp_path)
    items = index_export(str(src), Config(), keep="precise")
    assert len(items) == 60
    assert all("_jpg.rf.aBcD" in item.image for item in items.values())


def test_index_rejects_a_labels_file_that_drifted(tmp_path):
    src = _make_export(tmp_path)
    (src / "_darknet.labels").write_text("car\ntruck")
    with pytest.raises(ValueError, match="_darknet.labels"):
        index_export(str(src), Config(), keep="precise")


def test_split_is_disjoint_and_respects_ratios(tmp_path):
    src = _make_export(tmp_path)
    items = index_export(str(src), Config(), keep="precise")
    assignment = split_ids(items, (0.70, 0.15, 0.15), seed=0)

    assert set(assignment) == set(items)
    counts = {s: sum(1 for v in assignment.values() if v == s)
              for s in ("train", "val", "test")}
    assert sum(counts.values()) == 60
    # l'arrondi cumule doit tenir malgre 11 strates de 5 a 6 elements
    assert counts["train"] == pytest.approx(42, abs=2)
    assert counts["val"] == pytest.approx(9, abs=2)
    assert counts["test"] == pytest.approx(9, abs=2)


def test_every_split_is_fed_even_with_tiny_strata(tmp_path):
    """Arrondir chaque strate isolement viderait le split test."""
    src = _make_export(tmp_path, n_ids=33)
    items = index_export(str(src), Config(), keep="precise")
    assignment = split_ids(items, (0.70, 0.15, 0.15), seed=0)
    for split in ("train", "val", "test"):
        assert sum(1 for v in assignment.values() if v == split) > 0


def test_variant_all_keeps_both_copies_in_the_same_split(tmp_path):
    """Sinon les deux exports de la meme image fuient entre train et val."""
    src = _make_export(tmp_path, n_ids=40)
    items = index_export(str(src), Config(), keep="all")
    assert len(items) == 80

    assignment = split_ids(items, (0.70, 0.15, 0.15), seed=0)
    per_base: dict[str, set[str]] = {}
    for key, split in assignment.items():
        per_base.setdefault(items[key].base_id, set()).add(split)
    assert all(len(splits) == 1 for splits in per_base.values())


def test_split_is_deterministic(tmp_path):
    items = index_export(str(_make_export(tmp_path)), Config(), keep="precise")
    assert split_ids(items, (0.7, 0.15, 0.15), 0) == split_ids(items, (0.7, 0.15, 0.15), 0)
    assert split_ids(items, (0.7, 0.15, 0.15), 0) != split_ids(items, (0.7, 0.15, 0.15), 1)


def test_prepare_writes_physical_files_and_a_manifest(tmp_path):
    src = _make_export(tmp_path)
    root = tmp_path / "dataset"
    prepare(str(src), Config(), root=str(root), mode="copy", seed=0)

    for split in ("train", "val", "test"):
        images = sorted((root / "images" / split).glob("*.jpg"))
        labels = sorted((root / "labels" / split).glob("*.txt"))
        assert images and len(images) == len(labels)
        assert not images[0].is_symlink()  # mode copy : de vrais fichiers

    manifest = json.loads((root / "split_manifest.json").read_text())
    assert manifest["seed"] == 0 and manifest["variant"] == "precise"
    assert sum(manifest["counts"].values()) == 60
    assert len(manifest["assignment"]) == 60


def test_prepare_purges_a_stale_dataset(tmp_path):
    src = _make_export(tmp_path)
    root = tmp_path / "dataset"
    stale = root / "images" / "train"
    stale.mkdir(parents=True)
    (stale / "stale.jpg").write_text("x")

    prepare(str(src), Config(), root=str(root), mode="copy", seed=0)
    assert not (stale / "stale.jpg").exists()


def test_no_base_id_lands_in_two_splits(tmp_path):
    src = _make_export(tmp_path)
    root = tmp_path / "dataset"
    prepare(str(src), Config(), root=str(root), mode="copy", seed=0)

    manifest = json.loads((root / "split_manifest.json").read_text())
    seen: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for path in (root / "images" / split).glob("*.jpg"):
            base = manifest["stems"][path.stem]
            assert seen.setdefault(base, split) == split
