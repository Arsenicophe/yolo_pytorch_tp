# Mini-YOLO : config d'expérience, métriques, LR decay, split — Plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rendre le projet capable de mesurer sa qualité (mAP par classe), de comparer des expériences reproductibles, et corriger les défauts qui plafonnent l'apprentissage.

**Architecture:** Un `Config` (dataclass gelée, chargé depuis YAML) est construit au point d'entrée et injecté explicitement dans chaque module — aucun module n'importe de constante. Les données réelles passent par un split physique train/val/test. L'entraînement logue dans TensorBoard et sélectionne son checkpoint sur la mAP.

**Tech Stack:** Python 3.13, PyTorch ≥ 2.0, torchvision, numpy, pillow, pyyaml, tensorboard, pytest.

**Spec:** `docs/superpowers/specs/2026-08-23-yolo-experiments-design.md`

## Global Constraints

Ces règles s'appliquent à **chaque** tâche.

- **Aucun code mort.** Une fonction, un paramètre ou un import qui n'a plus d'appelant est supprimé dans la tâche qui le rend inutile — jamais laissé « au cas où ». Vérifier avec `grep -rn "<nom>" --include='*.py' .` avant de clore une tâche.
- **Aucune constante de config importée.** Après la tâche 11, `grep -rn "from config import" --include='*.py' .` ne doit renvoyer que `Config` (et `DEFAULT_ANCHORS`/`DEFAULT_CLASSES` dans `config.py` lui-même).
- **Signatures typées.** Annotations sur tous les paramètres et retours publics, y compris `-> None`.
- **Docstrings en français**, comme le code existant. Une ligne de résumé, puis les détails seulement s'ils ne sont pas évidents. Pas de docstring qui paraphrase la signature.
- **Pas de commentaire qui répète le code.** Un commentaire explique un *pourquoi* non évident (choix numérique, piège, contrainte du format).
- **TDD strict.** Le test échoue d'abord, pour la bonne raison. Un test qui passe du premier coup signale un test qui ne teste rien.
- **Un commit par tâche**, message en anglais impératif (`fix:`, `feat:`, `refactor:`, `test:`, `chore:`, `docs:`).
- **Vectoriser quand c'est gratuit.** Les boucles Python restent acceptables sur l'axe batch (16) ou sur les boîtes d'une image (~7) ; jamais sur les 1 280 anchors.
- **Valeurs figées par la spec**, à reprendre verbatim : `img_size=512`, `s=16`, `b=5`, `anchors = [[0.42,0.88],[1.03,1.43],[1.97,2.36],[3.29,4.58],[5.82,8.10]]`, `ignore_iou=0.6`, `score_threshold=0.3`, `max_boxes=50`, `eval_score_threshold=0.001`, `eval_max_boxes=100`, ratios de split `0.70/0.15/0.15`.
- **`pytest -q` passe intégralement** à la fin de chaque tâche, sans test ignoré ni `xfail` ajouté.

---

## Structure des fichiers

**Créés**

| Fichier | Responsabilité |
|---|---|
| `configs/base.yaml` | valeurs de référence, lisibles, une expérience par dérivation |
| `configs/unfreeze.yaml` | exemple d'expérience : backbone dégelé |
| `data/prepare_selfdriving.py` | export Roboflow → split physique train/val/test + purge |
| `scripts/kmeans_anchors.py` | k-means IoU sur les boîtes → anchors à recopier dans le YAML |
| `engine/metrics.py` | matching IoU, AP VOC, mAP par classe, precision/recall |
| `engine/tracking.py` | dossier de run, TensorBoard, `metrics.csv`, `config.yaml` |
| `tests/test_config.py`, `test_split.py`, `test_augment.py`, `test_metrics.py`, `test_kmeans_anchors.py`, `test_backbone.py` | couverture des modules neufs |

**Modifiés**

| Fichier | Changement |
|---|---|
| `config.py` | remplacé par la dataclass `Config` + chargement YAML |
| `yolo/boxes.py` | `box_iou` généralisée `(..., 4)`, ajout `box_iou_pairwise` |
| `yolo/decode.py` | injection `cfg` |
| `yolo/nms.py` | `cfg`, `batched_nms`, clamp `[0,1]`, `image_shape` obligatoire |
| `yolo/loss.py` | `cfg`, retour `(total, terms)`, objectness = IoU, ignore `noobj` |
| `data/dataset.py` | one-hot, repli d'anchor, `cfg`, retour `labels`, `yolo_collate`, augmentation |
| `model/backbone.py` | `@torch.no_grad()` retiré, `set_frozen()` |
| `model/detector.py` | injection `cfg` |
| `engine/train.py` | réécriture : CLI, seeding, groupes de LR, dégel, scheduler, mAP, tracking |
| `infer.py` | `--config`, nouveau format de checkpoint |
| `README.md`, `notebooks/01_train_colab.ipynb`, `.gitignore`, `requirements.txt` | mise à jour |

**Supprimés**

| Fichier | Raison |
|---|---|
| `data/download_data.py` | deux sources mortes, données déjà téléchargées, aucun test n'en dépend |

---

## Ordre des tâches

Les tâches 1 à 11 gardent la suite de tests **verte en permanence** grâce à un shim de compatibilité dans `config.py` (tâche 2), supprimé en tâche 11 une fois le dernier appelant migré.

| # | Tâche | Dépend de |
|---:|---|---|
| 1 | Ménage : `.gitignore`, `requirements`, suppression de `download_data.py` | — |
| 2 | `Config` + `configs/base.yaml` + shim de compatibilité | 1 |
| 3 | `yolo/boxes.py` : `box_iou` généralisée + `box_iou_pairwise` | 1 |
| 4 | `yolo/decode.py` : injection `cfg` | 2 |
| 5 | `yolo/nms.py` : `cfg`, NMS par classe, clamp, `image_shape` | 2, 3, 4 |
| 6 | `model/` : dégel réel du backbone + `cfg` | 2 |
| 7 | `data/dataset.py` : one-hot, repli d'anchor, `cfg`, `labels`, collate | 2, 3 |
| 8 | `data/dataset.py` : augmentation | 7 |
| 9 | `yolo/loss.py` : `cfg`, termes, objectness IoU, ignore | 2, 3, 4 |
| 10 | `infer.py` : `--config` | 5, 6 |
| 11 | Suppression du shim de compatibilité | 4–10 |
| 12 | `data/prepare_selfdriving.py` : split physique | 2 |
| 13 | `data/prepare_selfdriving.py` : `--purge-quantized` | 12 |
| 14 | `scripts/kmeans_anchors.py` | 2, 3 |
| 15 | `engine/metrics.py` : AP VOC + mAP | 2, 3, 5 |
| 16 | `engine/tracking.py` | 2 |
| 17 | `engine/train.py` : réécriture complète | 6, 7, 8, 9, 15, 16 |
| 18 | `README.md` + notebook Colab | tout |

---

### Task 1: Ménage — dépendances, `.gitignore`, suppression du téléchargeur

**Files:**
- Modify: `.gitignore`
- Modify: `requirements.txt`
- Delete: `data/download_data.py`

**Interfaces:**
- Consumes: rien
- Produces: `torchvision`, `tensorboard`, `pyyaml` installables ; `data.download_data` n'existe plus

- [ ] **Step 1: Vérifier que rien n'importe `download_data`**

```bash
grep -rn "download_data" --include='*.py' . ; grep -c "download_data" notebooks/01_train_colab.ipynb
```

Attendu : aucune ligne pour les `.py`, `2` pour le notebook (les deux cellules seront réécrites en tâche 18).

- [ ] **Step 2: Supprimer le fichier**

```bash
git rm data/download_data.py
```

- [ ] **Step 3: Mettre `requirements.txt` à jour**

```
torch>=2.0
torchvision>=0.15
numpy
pillow
pyyaml
matplotlib
tqdm
tensorboard
```

`kagglehub` disparaît : il ne servait qu'à la branche BDD100K supprimée.

- [ ] **Step 4: Ajouter les nouvelles exclusions à `.gitignore`**

Ajouter à la fin du fichier existant :

```
data/Self Driving Car/
runs/
```

`data/dataset/`, `model/checkpoints/`, `.pytest_cache/` et `.DS_Store` y sont déjà.

- [ ] **Step 5: Installer et vérifier que la suite collecte**

```bash
pip install -r requirements.txt
pytest -q
```

Attendu : plus aucune `ModuleNotFoundError: No module named 'torchvision'`. Un seul échec subsiste, `test_dataset.py::test_build_targets_single_box` (`assert 0.0 == 1.0`) — c'est le bug d'encodage de classe, corrigé en tâche 7. Ne pas le corriger ici.

- [ ] **Step 6: Vérifier que le dataset n'est plus suivi par git**

```bash
git status --short | grep "Self Driving Car"
```

Attendu : aucune sortie.

- [ ] **Step 7: Commit**

```bash
git add .gitignore requirements.txt
git commit -m "chore: drop dead download_data, add tensorboard/pyyaml, ignore dataset"
```

---

### Task 2: `Config` — dataclass gelée, chargement YAML, shim de compatibilité

**Files:**
- Modify: `config.py` (réécriture complète)
- Create: `configs/base.yaml`
- Create: `configs/unfreeze.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: rien
- Produces:
  - `Config` — dataclass gelée ; champs listés au Step 3 ; propriété `c: int` ; méthode `anchors_tensor(device: str | torch.device = "cpu") -> torch.Tensor` de forme `(b, 2)`
  - `Config.from_yaml(path: str | Path, overrides: Sequence[str] = ()) -> Config`
  - `Config.to_yaml(self, path: str | Path) -> None`
  - `DEFAULT_CLASSES: tuple[str, ...]`, `DEFAULT_ANCHORS: tuple[tuple[float, float], ...]`
  - **Shim temporaire** : `S`, `B`, `C`, `IMG_SIZE`, `ANCHORS`, `SCORE_THRESHOLD`, `IOU_THRESHOLD`, `MAX_BOXES`, `LAMBDA_COORD`, `LAMBDA_OBJ`, `LAMBDA_NOOBJ`, `LAMBDA_CLASS`, `DEVICE`, `BATCH_SIZE`, `LR`, `EPOCHS`, `FREEZE_BACKBONE` dérivés de `Config()`, pour que les modules non encore migrés continuent de fonctionner. Supprimé en tâche 11.

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_config.py` :

```python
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
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_config.py
```

Attendu : `ImportError: cannot import name 'Config' from 'config'`.

- [ ] **Step 3: Écrire `config.py`**

```python
"""Configuration d'une experience.

Un Config est construit une fois au point d'entree puis injecte explicitement
dans les modules (modele, loss, dataset, decodage). Aucun module n'importe de
constante : c'est ce qui permet de faire tourner deux configurations dans un
meme processus et de surcharger un hyperparametre depuis la ligne de commande.

    cfg = Config.from_yaml("configs/base.yaml", ["lr=3e-4", "epochs=30"])

Format d'une prediction par (cellule, anchor) : [tx, ty, tw, th, obj, cls_0..C-1],
soit 5 + C valeurs. Sortie du modele : (N, B*(5+C), S, S).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence, get_type_hints

import torch
import yaml

DEFAULT_CLASSES: tuple[str, ...] = (
    "biker", "car", "pedestrian", "trafficLight", "trafficLight-Green",
    "trafficLight-GreenLeft", "trafficLight-Red", "trafficLight-RedLeft",
    "trafficLight-Yellow", "trafficLight-YellowLeft", "truck",
)

# k-means IoU sur les 97 942 boites du dataset, en unites de cellule pour S=16
# (avg IoU 0.606 contre 0.356 pour les anchors YOLOv2-VOC).
# Reproductible avec : python -m scripts.kmeans_anchors --k 5 --s 16
DEFAULT_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.42, 0.88), (1.03, 1.43), (1.97, 2.36), (3.29, 4.58), (5.82, 8.10),
)

_SCHEDULERS = ("none", "cosine", "step", "plateau")


@lru_cache(maxsize=None)
def _anchors_tensor(anchors: tuple[tuple[float, float], ...], device: str) -> torch.Tensor:
    return torch.tensor(anchors, dtype=torch.float32, device=device)


@dataclass(frozen=True)
class Config:
    name: str = "base"
    seed: int = 0

    # image / grille
    classes: tuple[str, ...] = DEFAULT_CLASSES
    img_size: int = 512
    s: int = 16
    b: int = 5
    anchors: tuple[tuple[float, float], ...] = DEFAULT_ANCHORS

    # backbone
    freeze_backbone: bool = True
    unfreeze_epoch: int | None = 3
    unfreeze_layers: tuple[str, ...] = ("layer3", "layer4")
    backbone_lr_mult: float = 0.1

    # entrainement
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 10
    num_workers: int = 2
    device: str | None = None

    # decroissance du LR
    scheduler: str = "cosine"
    warmup_epochs: int = 1
    lr_min: float = 1e-5
    step_size: int = 10
    gamma: float = 0.1
    plateau_patience: int = 3

    # loss
    lambda_coord: float = 5.0
    lambda_obj: float = 1.0
    lambda_noobj: float = 0.5
    lambda_class: float = 1.0
    ignore_iou: float = 0.6

    # post-traitement (inference / affichage)
    score_threshold: float = 0.3
    iou_threshold: float = 0.5
    max_boxes: int = 50

    # post-traitement (calcul de la mAP)
    eval_score_threshold: float = 0.001
    eval_max_boxes: int = 100

    # augmentation (train uniquement)
    hflip: float = 0.5
    color_jitter: float = 0.2

    # evaluation
    map_iou: float = 0.5
    eval_max_images: int | None = 1000
    eval_every: int = 1
    log_images_every: int = 5

    def __post_init__(self) -> None:
        set_ = object.__setattr__  # dataclass gelee : contournement legitime
        set_(self, "classes", tuple(self.classes))
        set_(self, "unfreeze_layers", tuple(self.unfreeze_layers))
        set_(self, "anchors", tuple((float(w), float(h)) for w, h in self.anchors))
        if self.device is None:
            set_(self, "device", "cuda" if torch.cuda.is_available() else "cpu")
        self._validate()

    def _validate(self) -> None:
        if not self.classes:
            raise ValueError("classes est vide")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("classes contient des doublons")
        if self.img_size % 32 or self.img_size // 32 != self.s:
            raise ValueError(
                f"img_size={self.img_size} incoherent avec s={self.s} "
                f"(le backbone divise par 32, donc s doit valoir {self.img_size // 32})"
            )
        if len(self.anchors) != self.b:
            raise ValueError(f"anchors : {len(self.anchors)} valeurs pour b={self.b}")
        if any(w <= 0 or h <= 0 for w, h in self.anchors):
            raise ValueError("anchors : largeur et hauteur doivent etre strictement positives")
        if self.scheduler not in _SCHEDULERS:
            raise ValueError(f"scheduler={self.scheduler!r} inconnu, attendu {_SCHEDULERS}")
        for field_name in ("hflip", "score_threshold", "iou_threshold",
                           "eval_score_threshold", "map_iou", "ignore_iou"):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name}={value} hors de [0, 1]")
        if self.color_jitter < 0:
            raise ValueError(f"color_jitter={self.color_jitter} negatif")

    @property
    def c(self) -> int:
        return len(self.classes)

    def anchors_tensor(self, device: str | torch.device = "cpu") -> torch.Tensor:
        """Anchors (b, 2) en unites de cellule, memoises par device."""
        return _anchors_tensor(self.anchors, str(device))

    # --- serialisation ---

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: Sequence[str] = ()) -> "Config":
        raw = _read_with_extends(Path(path))
        raw.update(_parse_overrides(overrides))
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"cle(s) de config inconnue(s) : {sorted(unknown)}")
        return cls(**raw)

    def to_yaml(self, path: str | Path) -> None:
        data = asdict(self)
        data["anchors"] = [list(a) for a in self.anchors]
        data["classes"] = list(self.classes)
        data["unfreeze_layers"] = list(self.unfreeze_layers)
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def _read_with_extends(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Lit un YAML en suivant `extends:` (chemin relatif au fichier qui l'ecrit)."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"cycle dans les `extends` : {[str(p) for p in (*seen, path)]}")
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    merged = _read_with_extends(path.parent / parent, (*seen, path))
    merged.update(raw)
    return merged


def _parse_overrides(overrides: Sequence[str]) -> dict[str, Any]:
    """Convertit ["lr=3e-4", "epochs=30"] selon les annotations de Config."""
    hints = get_type_hints(Config)
    known = {f.name for f in fields(Config)}
    parsed: dict[str, Any] = {}
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"override malforme : {item!r}, attendu cle=valeur")
        if key not in known:
            raise ValueError(f"cle de config inconnue dans un override : {key!r}")
        parsed[key] = _coerce(key, text, hints[key])
    return parsed


def _coerce(key: str, text: str, hint: Any) -> Any:
    hint_str = str(hint)
    if text.lower() in ("null", "none"):
        if "None" not in hint_str:
            raise ValueError(f"{key} n'accepte pas null")
        return None
    if "tuple" in hint_str:
        raise ValueError(f"{key} est une sequence : editer le YAML plutot qu'un override")
    if "bool" in hint_str:
        if text.lower() not in ("true", "false"):
            raise ValueError(f"{key} attend true ou false, recu {text!r}")
        return text.lower() == "true"
    if "int" in hint_str:
        return int(text)
    if "float" in hint_str:
        return float(text)
    return text


# --- Shim de compatibilite, supprime en tache 11 ---------------------------
# Les modules pas encore migres vers l'injection de cfg lisent encore ces
# constantes. Ne rien ajouter ici.
_D = Config()
IMG_SIZE, S, B, C = _D.img_size, _D.s, _D.b, _D.c
CLASSES = list(_D.classes)
ANCHORS = _D.anchors_tensor()
FREEZE_BACKBONE = _D.freeze_backbone
BATCH_SIZE, LR, EPOCHS, DEVICE = _D.batch_size, _D.lr, _D.epochs, _D.device
SCORE_THRESHOLD, IOU_THRESHOLD, MAX_BOXES = _D.score_threshold, _D.iou_threshold, _D.max_boxes
LAMBDA_COORD, LAMBDA_OBJ = _D.lambda_coord, _D.lambda_obj
LAMBDA_NOOBJ, LAMBDA_CLASS = _D.lambda_noobj, _D.lambda_class
```

- [ ] **Step 4: Écrire `configs/base.yaml`**

Toutes les valeurs par défaut, explicitement — le fichier sert de documentation lisible et de point de départ à dériver.

```yaml
name: base
seed: 0

classes:
  - biker
  - car
  - pedestrian
  - trafficLight
  - trafficLight-Green
  - trafficLight-GreenLeft
  - trafficLight-Red
  - trafficLight-RedLeft
  - trafficLight-Yellow
  - trafficLight-YellowLeft
  - truck
img_size: 512
s: 16
b: 5
# k-means IoU sur les 97 942 boites du dataset (avg IoU 0.606 contre 0.356 pour VOC)
anchors:
  - [0.42, 0.88]
  - [1.03, 1.43]
  - [1.97, 2.36]
  - [3.29, 4.58]
  - [5.82, 8.10]

freeze_backbone: true
unfreeze_epoch: 3
unfreeze_layers: [layer3, layer4]
backbone_lr_mult: 0.1

batch_size: 16
lr: 1.0e-3
weight_decay: 0.0
epochs: 10
num_workers: 2
device: null

scheduler: cosine
warmup_epochs: 1
lr_min: 1.0e-5
step_size: 10
gamma: 0.1
plateau_patience: 3

lambda_coord: 5.0
lambda_obj: 1.0
lambda_noobj: 0.5
lambda_class: 1.0
ignore_iou: 0.6

score_threshold: 0.3
iou_threshold: 0.5
max_boxes: 50

eval_score_threshold: 0.001
eval_max_boxes: 100

hflip: 0.5
color_jitter: 0.2

map_iou: 0.5
eval_max_images: 1000
eval_every: 1
log_images_every: 5
```

- [ ] **Step 5: Écrire `configs/unfreeze.yaml`**

```yaml
# Compare le backbone gele de bout en bout au degel de layer3/layer4.
extends: base.yaml
name: frozen_all
unfreeze_epoch: null
epochs: 30
```

- [ ] **Step 6: Lancer les tests**

```bash
pytest -q tests/test_config.py
```

Attendu : 100 % PASS.

- [ ] **Step 7: Vérifier que le shim garde le reste vert**

```bash
pytest -q
```

Attendu : identique à la fin de la tâche 1 — seul `test_build_targets_single_box` échoue.

- [ ] **Step 8: Commit**

```bash
git add config.py configs/ tests/test_config.py
git commit -m "feat: add frozen Config dataclass with YAML loading and overrides"
```

---

### Task 3: `yolo/boxes.py` — IoU généralisée et IoU élément par élément

**Files:**
- Modify: `yolo/boxes.py`
- Test: `tests/test_boxes.py`

**Interfaces:**
- Consumes: rien
- Produces:
  - `box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor` — format coins, `(..., N, 4)` × `(..., M, 4)` → `(..., N, M)`, broadcast sur les dimensions de tête
  - `box_iou_pairwise(a: Tensor, b: Tensor) -> Tensor` — format coins, deux tenseurs de **même forme** `(..., 4)` → `(...)`, IoU élément par élément
  - `xywh_to_corners`, `corners_to_xywh`, `wh_iou` inchangées

`box_iou_pairwise` sert à la cible d'objectness (tâche 9) : une IoU par (cellule, anchor), sans produit croisé. `box_iou` généralisée sert au masque d'ignore (tâche 9) et au matching de la mAP (tâche 15).

- [ ] **Step 1: Écrire les tests qui échouent**

Ajouter à `tests/test_boxes.py` :

```python
from yolo.boxes import box_iou, box_iou_pairwise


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
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_boxes.py
```

Attendu : `ImportError: cannot import name 'box_iou_pairwise'`.

- [ ] **Step 3: Réécrire `box_iou` et ajouter `box_iou_pairwise`**

Remplacer `box_iou` dans `yolo/boxes.py` (la version actuelle indexe `[:, None, 0]`, ce qui la limite au 2D) :

```python
def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """IoU entre chaque paire de boites au format coins.

    (..., N, 4) x (..., M, 4) -> (..., N, M). Les dimensions de tete sont
    diffusees, ce qui permet de traiter un batch entier d'un coup.
    """
    a = boxes1.unsqueeze(-2)  # (..., N, 1, 4)
    b = boxes2.unsqueeze(-3)  # (..., 1, M, 4)
    inter = _intersection_area(a, b)
    return inter / (_area(a) + _area(b) - inter).clamp(min=1e-9)


def box_iou_pairwise(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU element par element entre deux tenseurs de meme forme (..., 4) -> (...).

    Contrairement a box_iou, ne calcule aucun produit croise : la boite i de `a`
    n'est comparee qu'a la boite i de `b`.
    """
    inter = _intersection_area(a, b)
    return inter / (_area(a) + _area(b) - inter).clamp(min=1e-9)


def _intersection_area(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x1 = torch.maximum(a[..., 0], b[..., 0])
    y1 = torch.maximum(a[..., 1], b[..., 1])
    x2 = torch.minimum(a[..., 2], b[..., 2])
    y2 = torch.minimum(a[..., 3], b[..., 3])
    return (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)


def _area(boxes: torch.Tensor) -> torch.Tensor:
    return ((boxes[..., 2] - boxes[..., 0]).clamp(min=0)
            * (boxes[..., 3] - boxes[..., 1]).clamp(min=0))
```

Le `clamp(min=0)` dans `_area` protège contre une boîte inversée (`x2 < x1`), qui donnerait sinon une aire négative et une IoU aberrante.

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_boxes.py
```

Attendu : 100 % PASS, y compris les tests existants — `box_iou` garde son comportement `(N,4) × (M,4) → (N,M)`.

- [ ] **Step 5: Vérifier les appelants existants**

```bash
grep -rn "box_iou" --include='*.py' .
```

Attendu : seulement `yolo/boxes.py` et `tests/test_boxes.py`. Aucun autre module ne l'utilise encore.

- [ ] **Step 6: Commit**

```bash
git add yolo/boxes.py tests/test_boxes.py
git commit -m "feat: generalize box_iou to batched shapes, add box_iou_pairwise"
```

---

### Task 4: `yolo/decode.py` — injection du `cfg`

**Files:**
- Modify: `yolo/decode.py`
- Test: `tests/test_decode.py`

**Interfaces:**
- Consumes: `Config` (tâche 2)
- Produces:
  - `reshape_output(pred: Tensor, cfg: Config) -> Tensor` — `(N, B*(5+C), S, S)` → `(N, S, S, B, 5+C)`
  - `decode_predictions(pred: Tensor, cfg: Config) -> tuple[Tensor, Tensor, Tensor]` — `boxes_xywh (N,S,S,B,4)` normalisées `[0,1]`, `confidence (N,S,S,B,1)`, `class_probs (N,S,S,B,C)`

Le paramètre `anchors` optionnel disparaît : les anchors viennent du `cfg`, et aucun appelant ne le surchargeait.

- [ ] **Step 1: Écrire le test qui échoue**

Ajouter à `tests/test_decode.py` :

```python
from config import Config
from yolo.decode import decode_predictions, reshape_output


def test_decode_places_box_in_its_own_cell():
    cfg = Config()
    pred = torch.zeros(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    boxes, conf, probs = decode_predictions(pred, cfg)

    # tx = ty = 0 -> sigmoid = 0.5 -> centre au milieu de la cellule (i, j)
    i, j, a = 3, 5, 2
    cx, cy = boxes[0, i, j, a, 0], boxes[0, i, j, a, 1]
    assert torch.allclose(cx, torch.tensor((j + 0.5) / cfg.s))
    assert torch.allclose(cy, torch.tensor((i + 0.5) / cfg.s))

    # tw = th = 0 -> w = anchor / S
    anchor = cfg.anchors_tensor()[a]
    assert torch.allclose(boxes[0, i, j, a, 2], anchor[0] / cfg.s)
    assert torch.allclose(boxes[0, i, j, a, 3], anchor[1] / cfg.s)

    assert torch.allclose(conf, torch.full_like(conf, 0.5))
    assert torch.allclose(probs.sum(-1), torch.ones(1, cfg.s, cfg.s, cfg.b))


def test_reshape_output_roundtrip():
    cfg = Config()
    n_attr = 5 + cfg.c
    pred = torch.arange(n_attr * cfg.b * cfg.s * cfg.s).float()
    pred = pred.reshape(1, cfg.b * n_attr, cfg.s, cfg.s)
    out = reshape_output(pred, cfg)
    assert out.shape == (1, cfg.s, cfg.s, cfg.b, n_attr)
    # canal c <-> (anchor c // n_attr, attribut c % n_attr), a la cellule (i, j)
    assert out[0, 2, 7, 3, 4] == pred[0, 3 * n_attr + 4, 2, 7]


def test_decode_accepts_already_reshaped_input():
    cfg = Config()
    pred = torch.randn(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    a = decode_predictions(pred, cfg)[0]
    b = decode_predictions(reshape_output(pred, cfg), cfg)[0]
    assert torch.allclose(a, b)
```

- [ ] **Step 2: Lancer le test pour le voir échouer**

```bash
pytest -q tests/test_decode.py
```

Attendu : `TypeError: decode_predictions() takes 1 positional argument but 2 were given` (ou l'équivalent sur `reshape_output`).

- [ ] **Step 3: Réécrire `yolo/decode.py`**

```python
"""Decodage des sorties brutes du modele en boites exploitables.

Le modele sort un tenseur (N, B*(5+C), S, S). On le remet en forme, puis on
applique les formules YOLO pour transformer (tx, ty, tw, th) en boites
(cx, cy, w, h) normalisees dans [0, 1]. Les classes sont mutuellement
exclusives par anchor (softmax), coherent avec la CrossEntropyLoss.
"""

import torch

from config import Config


def reshape_output(pred: torch.Tensor, cfg: Config) -> torch.Tensor:
    """(N, B*(5+C), S, S) -> (N, S, S, B, 5+C)."""
    n = pred.shape[0]
    pred = pred.view(n, cfg.b, 5 + cfg.c, cfg.s, cfg.s)
    return pred.permute(0, 3, 4, 1, 2).contiguous()


def cell_offsets(cfg: Config, device: torch.device | str = "cpu") -> torch.Tensor:
    """Indices (j, i) de chaque cellule, en forme (1, S, S, 1, 2) prete a diffuser.

    j est la colonne (axe x), i la ligne (axe y) : c'est l'ordre attendu par
    (cx, cy). Partage entre le decodage et la loss pour eviter deux conventions.
    """
    rng = torch.arange(cfg.s, device=device, dtype=torch.float32)
    j = rng.view(1, cfg.s).expand(cfg.s, cfg.s)
    i = rng.view(cfg.s, 1).expand(cfg.s, cfg.s)
    return torch.stack([j, i], dim=-1).view(1, cfg.s, cfg.s, 1, 2)


def decode_predictions(
    pred: torch.Tensor, cfg: Config
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode les sorties brutes en boites normalisees + scores.

    Entree  : pred (N, B*(5+C), S, S) ou deja (N, S, S, B, 5+C).
    Sortie (boites normalisees dans [0, 1]) :
        boxes_xywh  : (N, S, S, B, 4)  au format (cx, cy, w, h)
        confidence  : (N, S, S, B, 1)  = sigma(obj)
        class_probs : (N, S, S, B, C)  = softmax(cls)

    Formules (cellule (i=ligne, j=colonne), anchor (pw, ph) en unites de grille) :
        cx = (sigma(tx) + j) / S,  cy = (sigma(ty) + i) / S
        w  = pw * exp(tw) / S,     h  = ph * exp(th) / S
    """
    if pred.dim() == 4:
        pred = reshape_output(pred, cfg)

    anchors = cfg.anchors_tensor(pred.device)
    offsets = cell_offsets(cfg, pred.device)

    xy = (torch.sigmoid(pred[..., 0:2]) + offsets) / cfg.s
    wh = anchors * torch.exp(pred[..., 2:4]) / cfg.s
    boxes_xywh = torch.cat([xy, wh], dim=-1)

    confidence = torch.sigmoid(pred[..., 4:5])
    class_probs = torch.softmax(pred[..., 5:], dim=-1)
    return boxes_xywh, confidence, class_probs
```

`cell_offsets` est extrait pour être réutilisé par la loss (tâche 9), qui a besoin des mêmes coordonnées absolues en unités de grille. Deux implémentations séparées de la convention `(j, i)` seraient une source de bug silencieux.

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_decode.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Réparer les appelants**

`yolo/nms.py` et `yolo/loss.py` appellent encore l'ancienne signature. Les migrer complètement est le travail des tâches 5 et 9 ; ici, seulement passer `Config()` pour garder la suite verte :

```bash
grep -rn "decode_predictions\|reshape_output" --include='*.py' .
```

Dans `yolo/nms.py` et `yolo/loss.py`, remplacer les appels par `decode_predictions(pred, Config())` / `reshape_output(pred, Config())` et ajouter `from config import Config`. Ces lignes disparaissent aux tâches 5 et 9.

- [ ] **Step 6: Vérifier la suite complète**

```bash
pytest -q
```

Attendu : seul `test_build_targets_single_box` échoue.

- [ ] **Step 7: Commit**

```bash
git add yolo/decode.py tests/test_decode.py yolo/nms.py yolo/loss.py
git commit -m "refactor: inject Config into decode, extract shared cell_offsets"
```

---

### Task 5: `yolo/nms.py` — NMS par classe, clamp, `image_shape` obligatoire

**Files:**
- Modify: `yolo/nms.py`
- Test: `tests/test_nms.py`

**Interfaces:**
- Consumes: `Config` (2), `box_iou` (3), `decode_predictions` (4)
- Produces:
  - `filter_boxes(boxes, confidence, class_probs, threshold: float) -> tuple[Tensor, Tensor, Tensor]` — `(scores, boxes, classes)`
  - `nms(boxes: Tensor, scores: Tensor, classes: Tensor, iou_threshold: float, max_boxes: int) -> Tensor` — indices gardés, tri par score décroissant, **NMS indépendante par classe**
  - `yolo_eval(pred, cfg, image_shape: tuple[int, int], score_threshold: float | None = None, max_boxes: int | None = None) -> tuple[Tensor, Tensor, Tensor]` — `image_shape` est **positionnel obligatoire** ; les deux seuils valent `cfg.score_threshold` / `cfg.max_boxes` si omis

- [ ] **Step 1: Écrire les tests qui échouent**

Remplacer `tests/test_nms.py` :

```python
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
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_nms.py
```

Attendu : échecs sur la signature de `nms` (argument `classes` inconnu) et sur `test_nms_keeps_overlapping_boxes_of_different_classes`.

- [ ] **Step 3: Réécrire `yolo/nms.py`**

```python
"""Filtrage par score + Non-Max Suppression + evaluation complete.

Reprend yolo_filter_boxes / yolo_non_max_suppression / yolo_eval du TP Coursera
original, en PyTorch. Travaille sur des boites APLATIES (la grille est deja
"oubliee" : chaque ligne est une boite candidate).
"""

import torch
from torchvision.ops import batched_nms

from config import Config
from yolo.boxes import xywh_to_corners
from yolo.decode import decode_predictions


def filter_boxes(
    boxes: torch.Tensor,
    confidence: torch.Tensor,
    class_probs: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Garde les boites dont le meilleur score de classe atteint `threshold`."""
    box_scores = confidence * class_probs  # (K, C)
    box_class_scores, box_classes = torch.max(box_scores, dim=-1)

    mask = box_class_scores >= threshold
    return box_class_scores[mask], boxes[mask], box_classes[mask]


def nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    classes: torch.Tensor,
    iou_threshold: float,
    max_boxes: int,
) -> torch.Tensor:
    """Non-Max Suppression INDEPENDANTE PAR CLASSE.

    boxes: (P, 4) coins, scores: (P,), classes: (P,).
    Retour : indices des boites gardees, tries par score decroissant.

    batched_nms et non nms : une NMS class-agnostic supprimerait une voiture
    derriere un camion, ou un pieton devant une voiture, simplement parce que
    les deux boites se recouvrent.
    """
    keep = batched_nms(boxes, scores, classes, iou_threshold)
    return keep[:max_boxes]


def yolo_eval(
    pred: torch.Tensor,
    cfg: Config,
    image_shape: tuple[int, int],
    score_threshold: float | None = None,
    max_boxes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chaine complete pour UNE image : sorties brutes -> boites a l'echelle image.

    image_shape est (hauteur, largeur) de l'image d'origine, en pixels. Aucune
    valeur par defaut : la fournir fausse est silencieux et donne des boites a
    la mauvaise echelle.
    """
    score_threshold = cfg.score_threshold if score_threshold is None else score_threshold
    max_boxes = cfg.max_boxes if max_boxes is None else max_boxes

    if pred.dim() == 3:
        pred = pred.unsqueeze(0)

    boxes_xywh, confidence, class_probs = decode_predictions(pred, cfg)
    boxes_xywh = boxes_xywh[0].reshape(-1, 4)
    confidence = confidence[0].reshape(-1, 1)
    class_probs = class_probs[0].reshape(-1, cfg.c)

    boxes = xywh_to_corners(boxes_xywh).clamp(0.0, 1.0)
    scores, boxes, classes = filter_boxes(boxes, confidence, class_probs, score_threshold)
    keep = nms(boxes, scores, classes, cfg.iou_threshold, max_boxes)
    scores, boxes, classes = scores[keep], boxes[keep], classes[keep]

    height, width = image_shape
    scale = torch.tensor([width, height, width, height],
                         dtype=boxes.dtype, device=boxes.device)
    return scores, boxes * scale, classes
```

Deux corrections au passage : le clamp dans `[0, 1]` avant la mise à l'échelle (une boîte décodée peut déborder de l'image, `exp(tw)` n'étant pas borné), et la multiplication par un tenseur `scale` au lieu de `boxes[:, [0, 2]] *= width` — l'ancienne version modifiait le tenseur en place.

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_nms.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Réparer l'appelant `infer.py`**

`infer.py` appelle `yolo_eval(pred, image_shape=(H, W), score_threshold=..., iou_threshold=...)`. Le paramètre `iou_threshold` n'existe plus (il vient du `cfg`). Migration complète en tâche 10 ; ici, ajuster l'appel :

```python
scores, boxes, classes = yolo_eval(pred, Config(), (H, W), score_threshold=score_threshold)
```

et ajouter `from config import Config` en tête.

- [ ] **Step 6: Vérifier la suite complète**

```bash
pytest -q
```

Attendu : seul `test_build_targets_single_box` échoue.

- [ ] **Step 7: Commit**

```bash
git add yolo/nms.py tests/test_nms.py infer.py
git commit -m "fix: per-class NMS, clamp boxes to image, require image_shape"
```

---

### Task 6: `model/` — dégel réel du backbone, injection du `cfg`

**Files:**
- Modify: `model/backbone.py`
- Modify: `model/detector.py`
- Test: `tests/test_backbone.py` (créé)
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `Config` (2)
- Produces:
  - `BackbonePretrained(freeze: bool = True)` — `forward(x) -> tuple[Tensor, Tensor]` (`fine (N,256,2S,2S)`, `coarse (N,512,S,S)`)
  - `BackbonePretrained.set_frozen(frozen: bool, layers: Sequence[str] | None = None) -> None` — dégèle les couches nommées (`requires_grad=True`) **et** les repasse en mode `train`
  - `TinyYOLO(cfg: Config, backbone: nn.Module | None = None)` — `forward(x) -> Tensor (N, B*(5+C), S, S)`
  - `reorg(x: Tensor, stride: int = 2) -> Tensor` inchangée

Le `@torch.no_grad()` qui décorait `forward` bloquait tout gradient : `freeze_backbone: false` ne dégelait rien, en silence. Le `no_grad` devient conditionnel et interne.

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_backbone.py` :

```python
import torch

from config import Config
from model.backbone import BackbonePretrained


def _small_cfg() -> Config:
    return Config(img_size=64, s=2)


def test_frozen_backbone_produces_no_gradient():
    bb = BackbonePretrained(freeze=True)
    assert all(not p.requires_grad for p in bb.parameters())
    fine, _ = bb(torch.randn(1, 3, 64, 64))
    assert not fine.requires_grad  # no_grad interne : rien a retropropager


def test_unfrozen_backbone_receives_gradient():
    bb = BackbonePretrained(freeze=True)
    bb.set_frozen(False, layers=("layer3", "layer4"))

    _, coarse = bb(torch.randn(1, 3, 64, 64))
    coarse.sum().backward()

    layer4_weight = bb.layer4[0].conv1.weight
    assert layer4_weight.requires_grad
    assert layer4_weight.grad is not None and layer4_weight.grad.abs().sum() > 0


def test_unfreeze_only_touches_the_named_layers():
    bb = BackbonePretrained(freeze=True)
    bb.set_frozen(False, layers=("layer4",))

    assert all(p.requires_grad for p in bb.layer4.parameters())
    assert all(not p.requires_grad for p in bb.stem.parameters())


def test_unfreeze_puts_batchnorm_back_in_train_mode():
    """Piege classique : les poids se degelent mais les BN restent figees."""
    bb = BackbonePretrained(freeze=True)
    bb.train()
    assert not bb.layer4.training

    bb.set_frozen(False, layers=("layer3", "layer4"))
    bb.train()
    assert bb.layer4.training
    # stem repasse en train lui aussi : les activations en amont ont change, donc
    # ses BatchNorm doivent suivre la nouvelle distribution plutot que rester sur
    # celles d'ImageNet. Ses poids restent geles via requires_grad, ce que verifie
    # test_unfreeze_only_touches_the_named_layers.
    assert bb.stem.training


def test_backbone_shapes_follow_the_image_size():
    cfg = _small_cfg()
    fine, coarse = BackbonePretrained(freeze=True)(torch.randn(2, 3, cfg.img_size, cfg.img_size))
    assert fine.shape == (2, 256, 2 * cfg.s, 2 * cfg.s)
    assert coarse.shape == (2, 512, cfg.s, cfg.s)
```

Remplacer `tests/test_model.py` :

```python
import torch

from config import Config
from model.backbone import BackbonePretrained
from model.detector import TinyYOLO, reorg


def _small_cfg() -> Config:
    return Config(img_size=64, s=2)


def test_reorg_shape_and_value_preserving():
    x = torch.arange(2 * 8 * 4 * 4).float().reshape(2, 8, 4, 4)
    y = reorg(x, stride=2)
    assert y.shape == (2, 32, 2, 2)
    assert torch.allclose(x.sum(), y.sum())
    assert torch.equal(torch.sort(x.flatten()).values, torch.sort(y.flatten()).values)


def test_pretrained_backbone_shape():
    cfg = _small_cfg()
    bb = BackbonePretrained(freeze=True)
    fine, coarse = bb(torch.randn(2, 3, cfg.img_size, cfg.img_size))
    assert fine.shape == (2, 256, 2 * cfg.s, 2 * cfg.s)
    assert coarse.shape == (2, 512, cfg.s, cfg.s)
    assert all(not p.requires_grad for p in bb.parameters())


def test_detector_output_shape_follows_config():
    cfg = _small_cfg()
    out = TinyYOLO(cfg)(torch.randn(2, 3, cfg.img_size, cfg.img_size))
    assert out.shape == (2, cfg.b * (5 + cfg.c), cfg.s, cfg.s)


def test_detector_head_adapts_to_a_different_class_count():
    cfg = Config(img_size=64, s=2, classes=("car", "truck"))
    out = TinyYOLO(cfg)(torch.randn(1, 3, cfg.img_size, cfg.img_size))
    assert out.shape == (1, cfg.b * (5 + 2), cfg.s, cfg.s)
```

Les tests tournent en `img_size=64` : un passage resnet18 en 512×512 coûte plusieurs secondes, et la forme testée ne dépend pas de la résolution.

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_backbone.py tests/test_model.py
```

Attendu : `AttributeError: 'BackbonePretrained' object has no attribute 'set_frozen'`, et `test_unfrozen_backbone_receives_gradient` échoue parce que `forward` est sous `@torch.no_grad()`.

- [ ] **Step 3: Réécrire `model/backbone.py`**

```python
"""Backbone resnet18 pre-entraine, adapte au schema PASSTHROUGH de YOLOv2.

Renvoie deux cartes de features :
    fine   : (N, 256, S*2, S*2)  -> details fins (÷16), pour les petits objets
    coarse : (N, 512, S, S)      -> semantique profonde (÷32), grille de detection
La tete (model/detector.py) fusionne les deux via un reorg (space-to-depth).
"""

from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class BackbonePretrained(nn.Module):
    """resnet18 (ImageNet) coupe en deux : jusqu'a layer3 (fine) et layer4 (coarse).

    Les images arrivent en [0, 1] ; la normalisation ImageNet est appliquee ici.
    `freeze=True` gele les poids et fige BatchNorm en eval. set_frozen() permet
    de degeler en cours d'entrainement (voir engine/train.py).
    """

    def __init__(self, freeze: bool = True) -> None:
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3,  # -> (N, 256, S*2, S*2)
        )
        self.layer4 = net.layer4  # -> (N, 512, S, S)
        # layer3 est le dernier bloc de stem ; le nommer permet de le degeler seul
        self._named_blocks: dict[str, nn.Module] = {
            "layer3": net.layer3,
            "layer4": net.layer4,
        }

        self.frozen = freeze
        if freeze:
            for p in self.parameters():
                p.requires_grad = False

        # buffers (pas parametres) : suivent le .to(device) du modele
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def set_frozen(self, frozen: bool, layers: Sequence[str] | None = None) -> None:
        """Gele ou degele le backbone ; `layers` restreint aux blocs nommes.

        Repasse aussi les BatchNorm concernees en mode train : sans ca les poids
        se degelent mais les statistiques restent figees sur celles d'ImageNet,
        et le degel n'apporte presque rien.
        """
        if layers is None:
            targets: list[nn.Module] = [self]
        else:
            unknown = set(layers) - set(self._named_blocks)
            if unknown:
                raise ValueError(f"couche(s) inconnue(s) : {sorted(unknown)}, "
                                 f"attendu parmi {sorted(self._named_blocks)}")
            targets = [self._named_blocks[name] for name in layers]

        for module in targets:
            for p in module.parameters():
                p.requires_grad = not frozen
            module.train(not frozen)

        self.frozen = frozen and layers is None

    def train(self, mode: bool = True) -> "BackbonePretrained":
        super().train(mode)
        if self.frozen:
            self.stem.eval()
            self.layer4.eval()  # fige les stats de BatchNorm du backbone gele
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad() if self.frozen else torch.enable_grad():
            x = (x - self.mean) / self.std
            fine = self.stem(x)
            coarse = self.layer4(fine)
        return fine, coarse
```

Trois points. Le `requires_grad=False` sur les buffers de normalisation est retiré : un buffer n'a jamais de gradient, l'argument était sans effet. Le `no_grad` devient un contexte conditionnel — le gain mémoire est conservé quand le backbone est gelé, et le dégel fonctionne réellement. `set_frozen(False, layers=...)` laisse `self.frozen` à `True` seulement si le dégel est total, sinon `train()` re-figerait tout.

Après un dégel partiel, `self.frozen` passe à `False`, donc `train()` ne force plus `stem.eval()` — mais `stem` contient `layer1`/`layer2` qui doivent rester gelés. Leurs paramètres ont `requires_grad=False`, donc ils n'apprennent pas ; leurs BatchNorm, elles, repassent en mode train. C'est le comportement voulu : le reste du réseau ayant changé, les statistiques doivent suivre la nouvelle distribution d'activations.

- [ ] **Step 4: Réécrire `model/detector.py`**

Seule la construction change — le `cfg` remplace les imports de constantes :

```python
"""Detecteur : backbone (fine + coarse) + tete YOLO avec PASSTHROUGH.

La tete rebranche la carte fine dans la couche finale via un reorg
(space-to-depth), comme YOLOv2, pour mieux voir les petits objets.
Sortie brute : (N, B*(5+C), S, S). Pas d'activation finale (voir decode/loss).
"""

import torch
import torch.nn as nn

from config import Config
from model.backbone import BackbonePretrained


class ConvBlock(nn.Module):
    """Conv k×k -> BatchNorm -> LeakyReLU(0.1). `kernel_size=1` pour un 1×1."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


def reorg(x: torch.Tensor, stride: int = 2) -> torch.Tensor:
    """space_to_depth : (N, C, H, W) -> (N, C*stride^2, H/stride, W/stride).

    Regroupe chaque bloc `stride x stride` de pixels dans la dimension des
    canaux. Rearrangement sans perte : aucune valeur n'est jetee.
    """
    n, c, h, w = x.shape
    x = x.view(n, c, h // stride, stride, w // stride, stride)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    return x.view(n, c * stride * stride, h // stride, w // stride)


class TinyYOLO(nn.Module):
    def __init__(self, cfg: Config, backbone: nn.Module | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone or BackbonePretrained(freeze=cfg.freeze_backbone)
        # Le backbone renvoie fine (256 canaux) et coarse (512 canaux).
        self.reduce = ConvBlock(256, 64, kernel_size=1)  # compresse la carte fine
        self.neck = ConvBlock(768, 512)  # reorg(64) -> 256 ; +512 coarse = 768
        self.head = nn.Conv2d(512, cfg.b * (5 + cfg.c), kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (N, 3, IMG_SIZE, IMG_SIZE) -> (N, B*(5+C), S, S)."""
        fine, coarse = self.backbone(x)
        merged = torch.cat([reorg(self.reduce(fine), stride=2), coarse], dim=1)
        return self.head(self.neck(merged))
```

`build_backbone()` est supprimée : elle n'avait qu'un appelant, désormais inline.

- [ ] **Step 5: Lancer les tests**

```bash
pytest -q tests/test_backbone.py tests/test_model.py
```

Attendu : 100 % PASS.

- [ ] **Step 6: Vérifier qu'aucun appelant de `build_backbone` ne subsiste**

```bash
grep -rn "build_backbone" --include='*.py' .
```

Attendu : aucune sortie.

- [ ] **Step 7: Réparer les appelants de `TinyYOLO()`**

```bash
grep -rn "TinyYOLO(" --include='*.py' .
```

`engine/train.py`, `infer.py` et `tests/test_overfit.py` construisent `TinyYOLO()` sans argument. Passer `Config()` — la migration complète vient aux tâches 10 et 17.

- [ ] **Step 8: Vérifier la suite complète**

```bash
pytest -q
```

Attendu : seul `test_build_targets_single_box` échoue.

- [ ] **Step 9: Commit**

```bash
git add model/ tests/test_backbone.py tests/test_model.py engine/train.py infer.py tests/test_overfit.py
git commit -m "fix: make backbone unfreezing actually work, inject Config into detector"
```

---

### Task 7: `data/dataset.py` — one-hot, repli d'anchor, `cfg`, labels bruts

**Files:**
- Modify: `data/dataset.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `Config` (2), `wh_iou` (existant)
- Produces:
  - `build_targets(labels: Tensor, cfg: Config) -> Tensor` — `(S, S, B, 5+C)`
  - `YoloDataset(split: str, cfg: Config, root: str = ROOT, augment: bool | None = None)` — `__getitem__ -> tuple[Tensor, Tensor, Tensor]` (`image (3,H,W)`, `target (S,S,B,5+C)`, `labels (n,5)`)
  - `yolo_collate(batch) -> tuple[Tensor, Tensor, list[Tensor]]`

- [ ] **Step 1: Écrire les tests qui échouent**

Remplacer `tests/test_dataset.py` :

```python
import torch

from config import Config
from data.dataset import build_targets, yolo_collate


def test_build_targets_encodes_one_box():
    cfg = Config()
    s = cfg.s
    # boite de 0.2 x 0.2 centree : en unites de grille 0.2*16 = 3.2
    labels = torch.tensor([[1.0, 0.5, 0.5, 0.2, 0.2]])
    target = build_targets(labels, cfg)

    i = j = int(0.5 * s)
    a = int(target[i, j, :, 4].argmax())

    # s=16 est pair, donc int(0.5*16) == 8 pile et l'offset dans la cellule est nul.
    # (a s=19, int(0.5*19) == 9 et l'offset valait 0.5 : valeur de l'ancien test.)
    assert torch.allclose(target[i, j, a, 0:2], torch.tensor([0.0, 0.0]), atol=1e-5)
    assert torch.allclose(target[i, j, a, 2:4], torch.tensor([0.2 * s, 0.2 * s]), atol=1e-5)
    assert target[i, j, a, 4].item() == 1.0
    # one-hot sur la classe 1, et rien ailleurs
    assert target[i, j, a, 5 + 1].item() == 1.0
    assert target[i, j, a, 5:].sum().item() == 1.0


def test_build_targets_is_empty_without_labels():
    cfg = Config()
    target = build_targets(torch.zeros((0, 5)), cfg)
    assert target.shape == (cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    assert target.sum().item() == 0.0


def test_build_targets_falls_back_to_the_next_free_anchor():
    """Trois boites identiques dans la meme cellule doivent occuper 3 anchors."""
    cfg = Config()
    labels = torch.tensor([[0.0, 0.5, 0.5, 0.05, 0.10]] * 3)
    target = build_targets(labels, cfg)

    i = j = int(0.5 * cfg.s)
    assert target[i, j, :, 4].sum().item() == 3.0
    assert target[..., 4].sum().item() == 3.0  # aucune ailleurs


def test_build_targets_drops_only_when_every_anchor_is_taken():
    cfg = Config()
    labels = torch.tensor([[0.0, 0.5, 0.5, 0.05, 0.10]] * (cfg.b + 2))
    target = build_targets(labels, cfg)
    assert target[..., 4].sum().item() == cfg.b


def test_build_targets_clamps_a_box_on_the_border():
    cfg = Config()
    target = build_targets(torch.tensor([[0.0, 1.0, 1.0, 0.1, 0.1]]), cfg)
    assert target[cfg.s - 1, cfg.s - 1, :, 4].sum().item() == 1.0


def test_yolo_collate_keeps_variable_length_labels():
    cfg = Config()
    batch = [
        (torch.zeros(3, 8, 8), torch.zeros(cfg.s, cfg.s, cfg.b, 5 + cfg.c), torch.zeros(2, 5)),
        (torch.zeros(3, 8, 8), torch.zeros(cfg.s, cfg.s, cfg.b, 5 + cfg.c), torch.zeros(5, 5)),
    ]
    images, targets, labels = yolo_collate(batch)
    assert images.shape == (2, 3, 8, 8)
    assert targets.shape == (2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    assert isinstance(labels, list) and [len(x) for x in labels] == [2, 5]
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_dataset.py
```

Attendu : `TypeError` sur la signature de `build_targets`, et `test_build_targets_falls_back_to_the_next_free_anchor` échoue avec `1.0 != 3.0`.

- [ ] **Step 3: Réécrire `data/dataset.py`**

```python
"""Dataset PyTorch au format YOLO + encodage de la cible d'entrainement.

Un exemple = (image, cible, labels). L'image est un tenseur (3, IMG_SIZE,
IMG_SIZE) dans [0, 1]. La cible est un tenseur (S, S, B, 5+C) : pour chaque
cellule et chaque anchor, la reponse attendue du modele (inverse du decodage).
Les labels bruts sont renvoyes en plus : la cible peut perdre des boites, et
mesurer la mAP contre elle reviendrait a la mesurer contre une verite terrain
amputee.
"""

import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import Config
from yolo.boxes import wh_iou

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")


def _load_labels(path: str) -> torch.Tensor:
    """Lit un fichier .txt YOLO -> tenseur (n, 5) : (classe, cx, cy, w, h)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return torch.zeros((0, 5))
    rows = []
    with open(path) as f:
        for line in f:
            values = line.split()
            if len(values) == 5:
                rows.append([float(v) for v in values])
    return torch.tensor(rows) if rows else torch.zeros((0, 5))


def build_targets(labels: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Construit la cible (S, S, B, 5+C) a partir des boites verite terrain.

    Chaque boite prend l'anchor de meilleure IoU largeur/hauteur dans sa cellule.
    Si cet anchor est deja pris, on se rabat sur le suivant par ordre d'IoU
    decroissante : la regle naive (jeter la boite) perdait 15,8 % de la verite
    terrain sur ce dataset, dont 29 % des pietons.
    """
    s, b = cfg.s, cfg.b
    target = torch.zeros((s, s, b, 5 + cfg.c))
    if labels.numel() == 0:
        return target

    cls = labels[:, 0].long()
    cx, cy, w, h = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]

    # cellule responsable, bornee a [0, S-1]
    col = (cx * s).long().clamp(0, s - 1)
    row = (cy * s).long().clamp(0, s - 1)

    # anchors du meilleur au pire, par IoU largeur/hauteur
    box_wh = torch.stack([w * s, h * s], dim=1)
    order = wh_iou(box_wh, cfg.anchors_tensor()).argsort(dim=1, descending=True)

    for k in range(labels.shape[0]):
        i, j = int(row[k]), int(col[k])
        for a in order[k].tolist():
            if target[i, j, a, 4] != 0:
                continue
            target[i, j, a, 0] = cx[k] * s - j  # offset dans la cellule
            target[i, j, a, 1] = cy[k] * s - i
            target[i, j, a, 2] = w[k] * s       # taille en unites de grille
            target[i, j, a, 3] = h[k] * s
            target[i, j, a, 4] = 1.0            # objet present
            target[i, j, a, 5 + int(cls[k])] = 1.0
            break

    return target


def yolo_collate(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Empile images et cibles, garde les labels en liste (longueurs variables)."""
    images, targets, labels = zip(*batch)
    return torch.stack(images), torch.stack(targets), list(labels)


class YoloDataset(Dataset):
    """Lit data/dataset/images/<split> + labels/<split>."""

    def __init__(
        self,
        split: str,
        cfg: Config,
        root: str = ROOT,
        augment: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.augment = split == "train" if augment is None else augment
        self.img_paths = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
        self.lbl_dir = os.path.join(root, "labels", split)
        if not self.img_paths:
            raise FileNotFoundError(
                f"Aucune image dans {os.path.join(root, 'images', split)}. "
                f"Lance d'abord : python -m data.prepare_selfdriving "
                f'--src "data/Self Driving Car/export"'
            )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        name = os.path.splitext(os.path.basename(img_path))[0]

        size = self.cfg.img_size
        image = Image.open(img_path).convert("RGB").resize((size, size))
        labels = _load_labels(os.path.join(self.lbl_dir, name + ".txt"))

        # np.array() copie -> tenseur inscriptible, evite le warning torch
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return tensor, build_targets(labels, self.cfg), labels
```

La boucle est en Python parce qu'elle porte sur ~7 boîtes par image et que le repli d'anchor est séquentiel par nature : l'anchor libre dépend des boîtes déjà placées. Vectoriser demanderait un `scatter` avec résolution de conflits, illisible pour un gain nul à cette taille.

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_dataset.py
```

Attendu : 100 % PASS. **C'est ici que `test_build_targets_single_box` cesse d'échouer** — le bug d'encodage de classe est corrigé.

- [ ] **Step 5: Réparer les appelants**

```bash
grep -rn "YoloDataset\|build_targets" --include='*.py' .
```

`engine/train.py` et `tests/test_overfit.py`. Dans `test_overfit.py`, ajouter `cfg = Config()` et passer `build_targets(..., cfg)`, `TinyYOLO(cfg)`. Dans `engine/train.py`, `YoloDataset("train", Config())` — réécriture complète en tâche 17.

- [ ] **Step 6: Vérifier la suite complète**

```bash
pytest -q
```

Attendu : **100 % PASS**, pour la première fois.

- [ ] **Step 7: Commit**

```bash
git add data/dataset.py tests/test_dataset.py tests/test_overfit.py engine/train.py
git commit -m "fix: one-hot class target and anchor fallback in build_targets"
```

---

### Task 8: `data/dataset.py` — augmentation train

**Files:**
- Modify: `data/dataset.py`
- Test: `tests/test_augment.py` (créé)

**Interfaces:**
- Consumes: `YoloDataset` (7)
- Produces:
  - `augment_sample(image: Image.Image, labels: Tensor, cfg: Config, rng: random.Random) -> tuple[Image.Image, Tensor]`

Appliquée avant `build_targets`, sur les boîtes normalisées, split train uniquement. Le `rng` est semé par `(cfg.seed, idx)` pour que deux workers ne tirent pas la même séquence et que le run reste reproductible.

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_augment.py` :

```python
import random

import numpy as np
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

    assert flipped[0, 1].item() == pytest_approx(0.75)   # cx -> 1 - cx
    assert flipped[0, 0].item() == 3.0                    # classe inchangee
    assert torch.allclose(flipped[0, 2:], labels[0, 2:])  # cy, w, h inchanges
    assert np.asarray(image)[0, 0, 0] == 255              # le noir est passe a droite


def pytest_approx(value: float) -> float:
    import pytest
    return pytest.approx(value)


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
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_augment.py
```

Attendu : `ImportError: cannot import name 'augment_sample'`.

- [ ] **Step 3: Ajouter `augment_sample` à `data/dataset.py`**

Import à ajouter en tête : `import random`, et `from PIL import Image, ImageEnhance`.

```python
def augment_sample(
    image: Image.Image,
    labels: torch.Tensor,
    cfg: Config,
    rng: random.Random,
) -> tuple[Image.Image, torch.Tensor]:
    """Augmentation d'entrainement : flip horizontal + jitter couleur.

    Le flip est legitime sur ce dataset : aucune classe n'est chirale
    (GreenLeft / RedLeft designent la fleche affichee par le feu, pas une
    orientation dans l'image), donc cx -> 1 - cx suffit, sans remap de classe.
    Le jitter ne touche que les pixels : les boites sont renvoyees telles quelles.
    """
    if rng.random() < cfg.hflip:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        if labels.numel():
            labels = labels.clone()
            labels[:, 1] = 1.0 - labels[:, 1]

    if cfg.color_jitter > 0:
        amount = cfg.color_jitter
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            image = enhancer(image).enhance(rng.uniform(1 - amount, 1 + amount))

    return image, labels
```

- [ ] **Step 4: Brancher l'augmentation dans `__getitem__`**

Remplacer le corps de `YoloDataset.__getitem__` après le chargement :

```python
        image = Image.open(img_path).convert("RGB").resize((size, size))
        labels = _load_labels(os.path.join(self.lbl_dir, name + ".txt"))

        if self.augment:
            # semee par (seed, idx) : reproductible, et deux workers ne tirent
            # pas la meme sequence
            image, labels = augment_sample(
                image, labels, self.cfg, random.Random((self.cfg.seed, idx).__hash__())
            )

        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return tensor, build_targets(labels, self.cfg), labels
```

Conséquence assumée : l'augmentation est **déterministe par index**, donc identique à chaque epoch. C'est le prix de la reproductibilité stricte demandée par le tuning ; documenté dans le README (tâche 18).

- [ ] **Step 5: Lancer les tests**

```bash
pytest -q tests/test_augment.py tests/test_dataset.py
```

Attendu : 100 % PASS.

- [ ] **Step 6: Commit**

```bash
git add data/dataset.py tests/test_augment.py
git commit -m "feat: add hflip and color jitter augmentation on the train split"
```

---

### Task 9: `yolo/loss.py` — termes séparés, objectness = IoU, ignore sur `noobj`

**Files:**
- Modify: `yolo/loss.py`
- Test: `tests/test_loss.py`

**Interfaces:**
- Consumes: `Config` (2), `box_iou`/`box_iou_pairwise`/`xywh_to_corners` (3), `reshape_output`/`cell_offsets` (4)
- Produces:
  - `YoloLoss(cfg: Config)` — `forward(pred: Tensor, target: Tensor) -> tuple[Tensor, dict[str, float]]`
  - clés du dict : `"coord"`, `"obj"`, `"noobj"`, `"class"` (floats détachés, somme = total)

- [ ] **Step 1: Écrire les tests qui échouent**

Remplacer `tests/test_loss.py` :

```python
import pytest
import torch

from config import Config
from yolo.loss import YoloLoss


def _target_with_one_box(cfg: Config, i: int = 6, j: int = 6, a: int = 1) -> torch.Tensor:
    target = torch.zeros(2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    target[0, i, j, a, 0:2] = torch.tensor([0.5, 0.5])
    target[0, i, j, a, 2:4] = torch.tensor([2.6, 2.6])
    target[0, i, j, a, 4] = 1.0
    target[0, i, j, a, 5 + 3] = 1.0
    return target


def test_loss_is_scalar_with_grad():
    cfg = Config()
    pred = torch.randn(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s, requires_grad=True)
    total, terms = YoloLoss(cfg)(pred, _target_with_one_box(cfg))

    assert total.dim() == 0 and total.item() >= 0
    total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_terms_sum_to_total():
    cfg = Config()
    pred = torch.randn(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    total, terms = YoloLoss(cfg)(pred, _target_with_one_box(cfg))

    assert set(terms) == {"coord", "obj", "noobj", "class"}
    assert sum(terms.values()) == pytest.approx(total.item(), rel=1e-5)


def test_objectness_target_is_the_iou_not_one():
    """Une prediction parfaite doit viser une confiance de 1 ; une prediction
    decalee doit viser l'IoU obtenue, donc produire une loss obj differente."""
    cfg = Config(lambda_coord=0.0, lambda_noobj=0.0, lambda_class=0.0)
    target = _target_with_one_box(cfg)
    i, j, a = 6, 6, 1

    perfect = torch.zeros(2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    perfect[0, i, j, a, 0:2] = 0.0                      # sigmoid(0) = 0.5 = cible
    anchor = cfg.anchors_tensor()[a]
    perfect[0, i, j, a, 2:4] = torch.log(torch.tensor([2.6, 2.6]) / anchor)
    perfect[0, i, j, a, 4] = 8.0                        # sigmoid ~ 1

    shifted = perfect.clone()
    shifted[0, i, j, a, 0:2] = 2.0                      # centre decale

    loss_perfect, _ = YoloLoss(cfg)(perfect, target)
    loss_shifted, _ = YoloLoss(cfg)(shifted, target)
    assert loss_shifted.item() > loss_perfect.item()
    assert loss_perfect.item() < 0.05                   # cible IoU ~ 1, logit 8


def test_ignore_mask_excludes_a_good_neighbour_from_noobj():
    """Un anchor non responsable qui recouvre bien l'objet n'est pas puni."""
    cfg = Config(lambda_coord=0.0, lambda_obj=0.0, lambda_class=0.0, ignore_iou=0.6)
    target = _target_with_one_box(cfg)
    i, j, a, neighbour = 6, 6, 1, 2

    pred = torch.zeros(2, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    pred[..., 4] = 6.0  # tout le monde tres confiant -> noobj eleve partout
    with_ignore = YoloLoss(cfg)(pred, target)[1]["noobj"]

    without_ignore = YoloLoss(Config(lambda_coord=0.0, lambda_obj=0.0,
                                     lambda_class=0.0, ignore_iou=1.0))(pred, target)[1]["noobj"]
    assert with_ignore < without_ignore


def test_no_object_gives_only_a_noobj_term():
    cfg = Config()
    pred = torch.randn(1, cfg.b * (5 + cfg.c), cfg.s, cfg.s)
    target = torch.zeros(1, cfg.s, cfg.s, cfg.b, 5 + cfg.c)
    total, terms = YoloLoss(cfg)(pred, target)

    assert terms["coord"] == 0.0 and terms["obj"] == 0.0 and terms["class"] == 0.0
    assert terms["noobj"] > 0.0
    assert total.item() == pytest.approx(terms["noobj"], rel=1e-5)


def test_objectness_target_does_not_leak_gradient_into_boxes():
    """La cible IoU doit etre detachee : sinon le reseau baisse sa loss en
    degradant ses boites pour faire baisser sa propre cible."""
    cfg = Config(lambda_coord=0.0, lambda_noobj=0.0, lambda_class=0.0)
    pred = torch.zeros(2, cfg.b * (5 + cfg.c), cfg.s, cfg.s, requires_grad=True)
    total, _ = YoloLoss(cfg)(pred, _target_with_one_box(cfg))
    total.backward()

    reshaped = pred.grad.view(2, cfg.b, 5 + cfg.c, cfg.s, cfg.s)
    assert reshaped[:, :, 0:4].abs().sum().item() == 0.0  # aucun gradient sur tx..th
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_loss.py
```

Attendu : `TypeError` (la signature `YoloLoss()` ne prend pas de `cfg`), puis `ValueError: too many values to unpack` sur le retour.

- [ ] **Step 3: Réécrire `yolo/loss.py`**

```python
"""Fonction de perte YOLO.

Compare la sortie brute du modele a la cible produite par build_targets, dans
"l'espace grille" (tailles en unites de cellule). Quatre termes :
    - coord : MSE sur le centre (apres sigmoid) et sqrt(w, h), cellules avec objet
    - obj   : BCE -> confiance = IoU(boite predite, boite vraie), anchor responsable
    - noobj : BCE -> confiance 0 partout ailleurs, sauf les anchors "a ignorer"
    - class : CrossEntropy (classes mutuellement exclusives), cellules avec objet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from yolo.boxes import box_iou, box_iou_pairwise, xywh_to_corners
from yolo.decode import cell_offsets, reshape_output


class YoloLoss(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """pred : (N, B*(5+C), S, S) brut. target : (N, S, S, B, 5+C).

        Retourne (total differentiable, termes detaches pour le logging).
        """
        cfg = self.cfg
        pred = reshape_output(pred, cfg)
        n = pred.shape[0]

        anchors = cfg.anchors_tensor(pred.device).view(1, 1, 1, cfg.b, 2)
        offsets = cell_offsets(cfg, pred.device)

        obj = target[..., 4] == 1

        pred_xy = torch.sigmoid(pred[..., 0:2])
        # clamp : exp() sature en inf des tw ~ 90, ce qui empoisonne toute la loss
        pred_wh = anchors * torch.exp(pred[..., 2:4].clamp(max=20.0))
        obj_logit = pred[..., 4]
        cls_logits = pred[..., 5:]

        # coordonnees absolues en unites de grille, pour les IoU
        pred_boxes = torch.cat([pred_xy + offsets, pred_wh], dim=-1)
        true_boxes = torch.cat([target[..., 0:2] + offsets, target[..., 2:4]], dim=-1)
        pred_corners = xywh_to_corners(pred_boxes)
        true_corners = xywh_to_corners(true_boxes)

        with torch.no_grad():
            # cible d'objectness : la qualite de la boite, pas un simple oui/non.
            # detach obligatoire, sinon le reseau degrade ses boites pour faire
            # baisser sa propre cible.
            obj_target = box_iou_pairwise(pred_corners, true_corners).clamp(0.0, 1.0)
            ignore = _ignore_mask(pred_corners, true_corners, obj, cfg.ignore_iou)

        noobj = ~obj & ~ignore

        # sqrt sur w/h : equilibre l'erreur entre petites et grosses boites
        coord = (
            F.mse_loss(pred_xy[obj], target[..., 0:2][obj], reduction="sum")
            + F.mse_loss(torch.sqrt(pred_wh[obj].clamp(min=1e-6)),
                         torch.sqrt(target[..., 2:4][obj].clamp(min=1e-6)),
                         reduction="sum")
        ) * cfg.lambda_coord

        obj_loss = F.binary_cross_entropy_with_logits(
            obj_logit[obj], obj_target[obj], reduction="sum"
        ) * cfg.lambda_obj
        noobj_loss = F.binary_cross_entropy_with_logits(
            obj_logit[noobj], torch.zeros_like(obj_logit[noobj]), reduction="sum"
        ) * cfg.lambda_noobj

        class_loss = F.cross_entropy(
            cls_logits[obj], target[..., 5:][obj].argmax(dim=-1), reduction="sum"
        ) * cfg.lambda_class

        terms = {"coord": coord, "obj": obj_loss, "noobj": noobj_loss, "class": class_loss}
        total = sum(terms.values()) / n
        return total, {k: (v / n).item() for k, v in terms.items()}


def _ignore_mask(
    pred_corners: torch.Tensor,
    true_corners: torch.Tensor,
    obj: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Anchors non responsables dont la boite recouvre quand meme bien un objet.

    Sans ce masque, un anchor voisin qui predit correctement l'objet est pousse
    vers une confiance nulle : le reseau recoit des signaux contradictoires et
    sa confiance monte tres lentement.
    """
    mask = torch.zeros_like(obj)
    for image in range(pred_corners.shape[0]):
        truths = true_corners[image][obj[image]]  # (G, 4)
        if truths.numel() == 0:
            continue
        ious = box_iou(pred_corners[image].reshape(-1, 4), truths)  # (S*S*B, G)
        mask[image] = (ious.max(dim=1).values > threshold).view(mask.shape[1:])
    return mask
```

La boucle de `_ignore_mask` porte sur l'axe batch (16 itérations) et non sur les anchors : à l'intérieur, tout est vectorisé sur les 1 280 boîtes de l'image. Un `box_iou` batché d'un coup demanderait de padder les vérités terrain à une longueur commune, pour un gain nul à cette taille.

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_loss.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Réparer les appelants**

```bash
grep -rn "YoloLoss" --include='*.py' .
```

`engine/train.py` et `tests/test_overfit.py` font `loss = criterion(pred, target)` puis `loss.backward()`. Adapter en `loss, _ = criterion(pred, target)`, et construire `YoloLoss(cfg)`.

- [ ] **Step 6: Vérifier la suite complète**

```bash
pytest -q
```

Attendu : 100 % PASS. `test_overfit.py` reste vert — c'est le signal que modèle, loss et cible restent cohérents entre eux.

- [ ] **Step 7: Commit**

```bash
git add yolo/loss.py tests/test_loss.py engine/train.py tests/test_overfit.py
git commit -m "feat: IoU objectness target, noobj ignore mask, per-term loss breakdown"
```

---

### Task 10: `infer.py` — `--config` et nouveau format de checkpoint

**Files:**
- Modify: `infer.py`

**Interfaces:**
- Consumes: `Config` (2), `yolo_eval` (5), `TinyYOLO` (6)
- Produces:
  - `load_model(ckpt_path: str, cfg: Config) -> TinyYOLO`
  - `predict(model, image_path, cfg, score_threshold=None) -> tuple[Image.Image, Tensor, Tensor, Tensor]`
  - `draw(pil, scores, boxes, classes, cfg) -> Image.Image`

Le checkpoint écrit en tâche 17 est un dict `{"model": state_dict, "epoch": int, "metrics": dict, "config": dict}`. `load_model` accepte les deux formes pour rester utilisable sur un ancien fichier.

- [ ] **Step 1: Réécrire `infer.py`**

```python
"""Inference : detecte les objets sur une image et dessine les boites.

Usage :
    python infer.py --ckpt runs/base_seed0/best.pt --image data/dataset/images/test/000000.jpg
"""

import argparse
import colorsys

import numpy as np
import torch
from PIL import Image, ImageDraw

from config import Config
from model.detector import TinyYOLO
from yolo.nms import yolo_eval


def load_model(ckpt_path: str, cfg: Config) -> TinyYOLO:
    """Charge un checkpoint. Accepte le dict complet ou un state_dict nu."""
    payload = torch.load(ckpt_path, map_location=cfg.device)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload

    model = TinyYOLO(cfg).to(cfg.device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict(
    model: TinyYOLO,
    image_path: str,
    cfg: Config,
    score_threshold: float | None = None,
) -> tuple[Image.Image, torch.Tensor, torch.Tensor, torch.Tensor]:
    pil = Image.open(image_path).convert("RGB")

    resized = pil.resize((cfg.img_size, cfg.img_size))
    x = torch.from_numpy(np.asarray(resized)).permute(2, 0, 1).float().div(255.0)
    x = x.unsqueeze(0).to(cfg.device)

    scores, boxes, classes = yolo_eval(
        model(x), cfg, (pil.height, pil.width), score_threshold=score_threshold
    )
    return pil, scores.cpu(), boxes.cpu(), classes.cpu()


def _class_color(idx: int) -> tuple[int, int, int]:
    """Couleur distincte et deterministe par indice de classe (teinte espacee)."""
    r, g, b = colorsys.hsv_to_rgb((idx * 0.618) % 1.0, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw(
    pil: Image.Image,
    scores: torch.Tensor,
    boxes: torch.Tensor,
    classes: torch.Tensor,
    cfg: Config,
) -> Image.Image:
    drawer = ImageDraw.Draw(pil)
    for score, box, cls in zip(scores, boxes, classes):
        x1, y1, x2, y2 = (float(v) for v in box)
        color = _class_color(int(cls))
        drawer.rectangle([x1, y1, x2, y2], outline=color, width=3)
        drawer.text((x1 + 2, max(0.0, y1 - 12)),
                    f"{cfg.classes[int(cls)]} {float(score):.2f}", fill=color)
    return pil


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--override", nargs="*", default=[], metavar="CLE=VALEUR")
    parser.add_argument("--ckpt", default="runs/base_seed0/best.pt")
    parser.add_argument("--out", default="prediction.jpg")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config, args.override)
    model = load_model(args.ckpt, cfg)
    pil, scores, boxes, classes = predict(model, args.image, cfg)
    print(f"{len(scores)} objet(s) detecte(s)")
    draw(pil, scores, boxes, classes, cfg).save(args.out)
    print(f"resultat -> {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Vérifier le CLI de bout en bout**

```bash
python - <<'PY'
import torch
from config import Config
from model.detector import TinyYOLO
cfg = Config()
torch.save({"model": TinyYOLO(cfg).state_dict(), "epoch": 0, "metrics": {}, "config": {}},
           "/tmp/smoke.pt")
PY
python infer.py --image "data/Self Driving Car/export/$(ls 'data/Self Driving Car/export' | head -1)" \
    --ckpt /tmp/smoke.pt --out /tmp/smoke.jpg
```

Attendu : une ligne `N objet(s) detecte(s)` et `/tmp/smoke.jpg` écrit. Le modèle n'est pas entraîné, donc `N` est arbitraire — on teste la chaîne, pas la qualité.

- [ ] **Step 3: Vérifier la suite**

```bash
pytest -q
```

Attendu : 100 % PASS.

- [ ] **Step 4: Commit**

```bash
git add infer.py
git commit -m "refactor: drive infer.py from a Config and the run checkpoint format"
```

---

### Task 11: Suppression du shim de compatibilité

**Files:**
- Modify: `config.py`

**Interfaces:**
- Consumes: tâches 4 à 10 terminées
- Produces: `config.py` n'exporte plus que `Config`, `DEFAULT_CLASSES`, `DEFAULT_ANCHORS`

- [ ] **Step 1: Vérifier qu'aucune constante n'est plus importée**

```bash
grep -rn "from config import" --include='*.py' . | grep -v "import Config"
```

Attendu : **aucune sortie**. Si une ligne subsiste, migrer ce module avant de continuer — supprimer le shim en le laissant casserait la suite.

- [ ] **Step 2: Vérifier les usages indirects**

```bash
grep -rn "config\.\(S\|B\|C\|IMG_SIZE\|ANCHORS\|CLASSES\|DEVICE\|LR\|EPOCHS\)\b" --include='*.py' .
```

Attendu : aucune sortie.

- [ ] **Step 3: Supprimer le bloc**

Retirer de `config.py` tout ce qui suit le commentaire `# --- Shim de compatibilite, supprime en tache 11 ---`, ainsi que la variable `_D`.

- [ ] **Step 4: Vérifier la suite complète**

```bash
pytest -q
```

Attendu : 100 % PASS. Toute `ImportError` ici désigne un appelant oublié.

- [ ] **Step 5: Vérifier qu'il ne reste aucun import mort**

```bash
python -c "import ast,sys,pathlib
for p in pathlib.Path('.').rglob('*.py'):
    if '.git' in p.parts: continue
    tree = ast.parse(p.read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    src = p.read_text()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                short = (a.asname or a.name).split('.')[0]
                if short not in names and src.count(short) < 2:
                    print(f'{p}:{node.lineno}: import inutilise {short}')"
```

Attendu : aucune sortie. Supprimer ce qui remonte.

- [ ] **Step 6: Commit**

```bash
git add config.py
git commit -m "refactor: drop the config compatibility shim, Config is the only entry point"
```

---

### Task 12: `data/prepare_selfdriving.py` — split physique train/val/test

**Files:**
- Create: `data/prepare_selfdriving.py`
- Test: `tests/test_split.py`

**Interfaces:**
- Consumes: `Config` (2)
- Produces:
  - `variant(hash_str: str) -> str` — `"quantized"` ou `"precise"`
  - `index_export(src: str, keep: str) -> dict[str, ExportItem]` — clé = id de base ; `ExportItem` est un `NamedTuple(base_id: str, image: str, label: str, classes: frozenset[int])`
  - `split_ids(items: dict[str, ExportItem], ratios: tuple[float, float, float], seed: int) -> dict[str, str]` — id → `"train"|"val"|"test"`
  - `prepare(src: str, cfg: Config, ratios=(0.70, 0.15, 0.15), seed: int = 0, mode: str = "copy", keep: str = "precise", root: str = ROOT) -> dict[str, str]`
  - `STEM_PATTERN: re.Pattern` — nom **public**, réutilisé par `scripts/kmeans_anchors.py` (tâche 14)

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_split.py` :

```python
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
            stem = src / f"{k:012d}_jpg.rf.{h}"
            Image.new("RGB", (32, 32)).save(stem.with_suffix(".jpg"))
            stem.with_suffix(".txt").write_text(f"{k % len(CLASSES)} 0.5 0.5 0.2 0.2\n")
    return src


def test_variant_classifies_both_hash_families():
    assert variant("ab1076063f0d399f0954c1db42814ed3") == "quantized"
    assert variant("3GhxeHoZGlImsYgesa2l") == "precise"
    assert variant("AB1076063F0D399F0954C1DB42814ED3") == "precise"  # majuscules


def test_index_keeps_only_the_precise_variant(tmp_path):
    src = _make_export(tmp_path)
    items = index_export(str(src), keep="precise")
    assert len(items) == 60
    assert all("_jpg.rf.aBcD" in item.image for item in items.values())


def test_index_rejects_a_labels_file_that_drifted(tmp_path):
    src = _make_export(tmp_path)
    (src / "_darknet.labels").write_text("car\ntruck")
    with pytest.raises(ValueError, match="_darknet.labels"):
        index_export(str(src), keep="precise")


def test_split_is_disjoint_and_respects_ratios(tmp_path):
    src = _make_export(tmp_path)
    items = index_export(str(src), keep="precise")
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
    items = index_export(str(src), keep="precise")
    assignment = split_ids(items, (0.70, 0.15, 0.15), seed=0)
    for split in ("train", "val", "test"):
        assert sum(1 for v in assignment.values() if v == split) > 0


def test_variant_all_keeps_both_copies_in_the_same_split(tmp_path):
    """Sinon les deux exports de la meme image fuient entre train et val."""
    src = _make_export(tmp_path, n_ids=40)
    items = index_export(str(src), keep="all")
    assert len(items) == 80

    assignment = split_ids(items, (0.70, 0.15, 0.15), seed=0)
    per_base: dict[str, set[str]] = {}
    for key, split in assignment.items():
        per_base.setdefault(items[key].base_id, set()).add(split)
    assert all(len(splits) == 1 for splits in per_base.values())


def test_split_is_deterministic(tmp_path):
    items = index_export(str(_make_export(tmp_path)), keep="precise")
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
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_split.py
```

Attendu : `ModuleNotFoundError: No module named 'data.prepare_selfdriving'`.

- [ ] **Step 3: Écrire `data/prepare_selfdriving.py`**

```python
"""Prepare un split physique train/val/test depuis l'export Roboflow.

    python -m data.prepare_selfdriving --src "data/Self Driving Car/export"

Le dossier source contient DEUX exports du meme dataset, distinguables par le
format du hash dans <id>_jpg.rf.<hash>.jpg :
    - "precise"   (base62, 15 000 images) : coordonnees a pleine precision
    - "quantized" (32 hex minuscules, 14 800 images) : coordonnees arrondies
      sur la grille 512x512, donc de l'information perdue
Seule la variante "precise" est utilisee par defaut.

Sortie :
    data/dataset/images/{train,val,test}/*.jpg
    data/dataset/labels/{train,val,test}/*.txt
    data/dataset/split_manifest.json
"""

import argparse
import json
import os
import random
import re
import shutil
from collections import defaultdict
from typing import NamedTuple

from config import Config

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")
SPLITS = ("train", "val", "test")

STEM_PATTERN = re.compile(r"^(?P<id>.+)_jpg\.rf\.(?P<hash>[0-9A-Za-z]+)$")


class ExportItem(NamedTuple):
    base_id: str
    image: str
    label: str
    classes: frozenset[int]


def variant(hash_str: str) -> str:
    """Classe un hash Roboflow : 32 hex minuscules -> export quantifie."""
    if (len(hash_str) == 32 and hash_str.islower()
            and all(c in "0123456789abcdef" for c in hash_str)):
        return "quantized"
    return "precise"


def index_export(src: str, keep: str) -> dict[str, ExportItem]:
    """Indexe l'export, en ne gardant qu'une variante. Cle = id de base."""
    _check_labels_file(src)

    items: dict[str, ExportItem] = {}
    unmatched = 0
    for name in sorted(os.listdir(src)):
        if not name.endswith(".jpg"):
            continue
        match = STEM_PATTERN.match(os.path.splitext(name)[0])
        if match is None:
            unmatched += 1
            continue
        if keep != "all" and variant(match["hash"]) != keep:
            continue
        label = os.path.join(src, os.path.splitext(name)[0] + ".txt")
        items[match["id"] if keep != "all" else os.path.splitext(name)[0]] = ExportItem(
            base_id=match["id"],
            image=os.path.join(src, name),
            label=label,
            classes=_classes_in(label),
        )
    if unmatched:
        print(f"[split] {unmatched} fichier(s) au nom inattendu, ignores")
    return items


def _check_labels_file(src: str) -> None:
    path = os.path.join(src, "_darknet.labels")
    if not os.path.exists(path):
        raise FileNotFoundError(f"_darknet.labels introuvable dans {src}")
    found = tuple(open(path).read().split())
    expected = Config().classes
    if found != expected:
        for k, (a, b) in enumerate(zip(found, expected)):
            if a != b:
                raise ValueError(
                    f"_darknet.labels diverge de config.classes a l'indice {k} : "
                    f"{a!r} != {b!r}"
                )
        raise ValueError(
            f"_darknet.labels a {len(found)} classes, config en attend {len(expected)}"
        )


def _classes_in(label_path: str) -> frozenset[int]:
    if not os.path.exists(label_path):
        return frozenset()
    with open(label_path) as f:
        return frozenset(int(line.split()[0]) for line in f if line.strip())


def split_ids(
    items: dict[str, ExportItem],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, str]:
    """Assigne chaque id a un split, stratifie par combinaison de classes.

    L'allocation est proportionnelle a la taille de chaque strate, donc la
    distribution des classes de chaque split reflete celle du set complet. Les
    images sans boite forment leur propre strate (frozenset vide).
    """
    rng = random.Random(seed)

    # On stratifie et on tire par ID DE BASE, jamais par fichier : avec
    # --variant all, les deux variantes d'une meme image doivent atterrir dans
    # le meme split, sinon la fuite train/val est garantie.
    by_base: dict[str, list[str]] = defaultdict(list)
    base_classes: dict[str, frozenset[int]] = {}
    for key, item in items.items():
        by_base[item.base_id].append(key)
        base_classes[item.base_id] = base_classes.get(item.base_id, frozenset()) | item.classes

    strata: dict[frozenset[int], list[str]] = defaultdict(list)
    for base_id, classes in base_classes.items():
        strata[classes].append(base_id)

    # Arrondi CUMULE : on suit la cible exacte accumulee sur toutes les strates
    # et on ne place que la difference avec ce qui est deja pose. Arrondir chaque
    # strate independamment priverait le split test des que les strates sont
    # petites (une strate de 5 donne round(3.5)=4 train, round(0.75)=1 val, 0 test).
    exact = [0.0, 0.0, 0.0]
    placed = [0, 0, 0]
    assignment: dict[str, str] = {}

    for classes in sorted(strata, key=lambda c: (len(c), sorted(c))):
        members = sorted(strata[classes])
        rng.shuffle(members)
        for k, ratio in enumerate(ratios):
            exact[k] += len(members) * ratio

        cursor = 0
        for k, split in enumerate(SPLITS):
            take = round(exact[k]) - placed[k]
            if k == len(SPLITS) - 1:
                take = len(members) - cursor  # le dernier absorbe le reste exact
            take = max(0, min(take, len(members) - cursor))
            for base_id in members[cursor:cursor + take]:
                for key in by_base[base_id]:  # toutes les variantes ensemble
                    assignment[key] = split
            placed[k] += take
            cursor += take

    return assignment


def prepare(
    src: str,
    cfg: Config,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
    mode: str = "copy",
    keep: str = "precise",
    root: str = ROOT,
) -> dict[str, str]:
    """Construit le split physique et renvoie l'assignation id -> split."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios={ratios} ne somment pas a 1")
    if mode not in ("copy", "symlink"):
        raise ValueError(f"mode={mode!r} inconnu, attendu copy ou symlink")

    items = index_export(src, keep)
    if not items:
        raise ValueError(f"aucune image de variante {keep!r} trouvee dans {src}")
    assignment = split_ids(items, ratios, seed)

    shutil.rmtree(root, ignore_errors=True)  # garantit un dataset coherent
    for split in SPLITS:
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)

    place = shutil.copyfile if mode == "copy" else os.symlink
    stems: dict[str, str] = {}
    counters = dict.fromkeys(SPLITS, 0)
    for key in sorted(assignment):
        item, split = items[key], assignment[key]
        stem = f"{counters[split]:06d}"
        counters[split] += 1
        stems[stem] = item.base_id
        place(os.path.abspath(item.image), os.path.join(root, "images", split, stem + ".jpg"))
        if os.path.exists(item.label):
            place(os.path.abspath(item.label),
                  os.path.join(root, "labels", split, stem + ".txt"))
        else:
            open(os.path.join(root, "labels", split, stem + ".txt"), "w").close()

    manifest = {
        "variant": keep, "mode": mode, "seed": seed, "ratios": list(ratios),
        "counts": counters, "assignment": assignment, "stems": stems,
    }
    with open(os.path.join(root, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    _report(items, assignment, cfg)
    return assignment


def _report(
    items: dict[str, ExportItem], assignment: dict[str, str], cfg: Config
) -> None:
    """Affiche la distribution des classes par split, en instances et en %."""
    counts = {split: [0] * cfg.c for split in SPLITS}
    for key, split in assignment.items():
        with open(items[key].label) as f:
            for line in f:
                if line.strip():
                    counts[split][int(line.split()[0])] += 1

    sizes = {s: sum(1 for v in assignment.values() if v == s) for s in SPLITS}
    print(f"[split] images : " + "  ".join(f"{s} {sizes[s]}" for s in SPLITS))
    header = "  ".join(f"{s:>16}" for s in SPLITS)
    print(f"{'classe':24s} {header}")
    for k, name in enumerate(cfg.classes):
        cells = []
        for split in SPLITS:
            total = max(sum(counts[split]), 1)
            cells.append(f"{counts[split][k]:8d} {100 * counts[split][k] / total:5.1f}%")
        print(f"{name:24s} " + "  ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="dossier export/ de Roboflow")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("copy", "symlink"), default="copy")
    parser.add_argument("--variant", choices=("precise", "quantized", "all"),
                        default="precise")
    args = parser.parse_args()

    prepare(args.src, Config.from_yaml(args.config), tuple(args.ratios),
            args.seed, args.mode, args.variant)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_split.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Lancer le split réel**

```bash
python -m data.prepare_selfdriving --src "data/Self Driving Car/export"
```

Attendu : `[split] images : train 10500  val 2250  test 2250` (à quelques unités près, les strates s'arrondissant indépendamment), puis le tableau de distribution. Vérifier que `car` reste autour de 65 % dans les trois splits — un écart franc signalerait une stratification cassée.

- [ ] **Step 6: Vérifier le résultat sur disque**

```bash
for s in train val test; do
  echo "$s: $(ls data/dataset/images/$s | wc -l) images, $(ls data/dataset/labels/$s | wc -l) labels"
done
python -c "
import json; m = json.load(open('data/dataset/split_manifest.json'))
print('total ids :', len(m['assignment']), '| variante :', m['variant'])
assert len(set(m['assignment'])) == 15000"
```

- [ ] **Step 7: Commit**

```bash
git add data/prepare_selfdriving.py tests/test_split.py
git commit -m "feat: physical stratified train/val/test split from the Roboflow export"
```

---

### Task 13: `--purge-quantized` — supprimer la variante inutile

**Files:**
- Modify: `data/prepare_selfdriving.py`
- Test: `tests/test_split.py`

**Interfaces:**
- Consumes: `prepare` (12)
- Produces: `purge_quantized(src: str, root: str = ROOT) -> int` — nombre de fichiers supprimés

Étape **séparée et postérieure** au split : si on efface la source avant de vérifier le résultat, il faut re-télécharger 1,2 Go.

- [ ] **Step 1: Écrire les tests qui échouent**

Ajouter à `tests/test_split.py` :

```python
from data.prepare_selfdriving import purge_quantized


def test_purge_refuses_without_a_manifest(tmp_path):
    src = _make_export(tmp_path)
    with pytest.raises(FileNotFoundError, match="split_manifest"):
        purge_quantized(str(src), root=str(tmp_path / "dataset"))
    assert len(list(src.glob("*.jpg"))) == 120  # rien n'a ete touche


def test_purge_refuses_when_the_manifest_disagrees_with_the_disk(tmp_path):
    src = _make_export(tmp_path)
    root = tmp_path / "dataset"
    prepare(str(src), Config(), root=str(root), mode="copy", seed=0)

    next((root / "images" / "train").glob("*.jpg")).unlink()
    with pytest.raises(ValueError, match="manifest"):
        purge_quantized(str(src), root=str(root))
    assert len(list(src.glob("*.jpg"))) == 120


def test_purge_removes_only_the_quantized_variant(tmp_path):
    src = _make_export(tmp_path)
    root = tmp_path / "dataset"
    prepare(str(src), Config(), root=str(root), mode="copy", seed=0)

    removed = purge_quantized(str(src), root=str(root))
    assert removed == 120  # 60 jpg + 60 txt

    survivors = list(src.glob("*.jpg"))
    assert len(survivors) == 60
    assert all(variant(p.stem.split("_jpg.rf.")[1]) == "precise" for p in survivors)
    assert (src / "_darknet.labels").exists()
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_split.py -k purge
```

Attendu : `ImportError: cannot import name 'purge_quantized'`.

- [ ] **Step 3: Ajouter `purge_quantized`**

```python
def purge_quantized(src: str, root: str = ROOT) -> int:
    """Supprime definitivement la variante quantifiee de l'export source.

    Refuse de s'executer tant que le split n'est pas verifie : le manifest doit
    exister et ses comptages correspondre a ce qui est reellement sur le disque.
    Sans cette garde, une source effacee sur un split rate impose de
    re-telecharger 1,2 Go.
    """
    manifest_path = os.path.join(root, "split_manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"split_manifest.json introuvable dans {root} : lance d'abord le split, "
            f"et verifie son resultat, avant de supprimer la source"
        )
    with open(manifest_path) as f:
        manifest = json.load(f)

    for split, expected in manifest["counts"].items():
        found = len(os.listdir(os.path.join(root, "images", split)))
        if found != expected:
            raise ValueError(
                f"le manifest annonce {expected} images en {split}, le disque en a "
                f"{found} : le split n'est pas dans l'etat decrit, purge annulee"
            )

    removed = 0
    for name in sorted(os.listdir(src)):
        stem, ext = os.path.splitext(name)
        if ext not in (".jpg", ".txt"):
            continue
        match = STEM_PATTERN.match(stem)
        if match is not None and variant(match["hash"]) == "quantized":
            os.remove(os.path.join(src, name))
            removed += 1

    print(f"[purge] {removed} fichier(s) de la variante quantifiee supprimes de {src}")
    return removed
```

Ajouter au CLI, dans `main()`, avant l'appel à `prepare` :

```python
    parser.add_argument("--purge-quantized", action="store_true",
                        help="supprime la variante quantifiee (apres un split verifie)")
```

```python
    if args.purge_quantized:
        purge_quantized(args.src)
        return
```

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_split.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Purger pour de vrai**

Vérifier d'abord que le split de la tâche 12 est intact, puis :

```bash
du -sh "data/Self Driving Car"
python -m data.prepare_selfdriving --purge-quantized --src "data/Self Driving Car/export"
du -sh "data/Self Driving Car"
```

Attendu : `[purge] 29600 fichier(s) ... supprimes`, et la taille passe d'environ 1,2 Go à 600 Mo.

- [ ] **Step 6: Commit**

```bash
git add data/prepare_selfdriving.py tests/test_split.py
git commit -m "feat: add guarded --purge-quantized to drop the redundant export variant"
```

---

### Task 14: `scripts/kmeans_anchors.py` — anchors mesurés sur le dataset

**Files:**
- Create: `scripts/__init__.py` (vide)
- Create: `scripts/kmeans_anchors.py`
- Test: `tests/test_kmeans_anchors.py`

**Interfaces:**
- Consumes: `Config` (2), `index_export`/`variant` (12)
- Produces:
  - `kmeans_iou(boxes: np.ndarray, k: int, seed: int = 0, max_iter: int = 300) -> tuple[np.ndarray, float]` — `boxes` de forme `(n, 2)` en unités de grille ; retourne `(centres (k,2) triés par aire, avg IoU)`
  - `avg_iou(boxes: np.ndarray, anchors: np.ndarray) -> float`
  - `load_boxes(src: str, s: int, keep: str = "precise") -> np.ndarray`

Le script **n'écrit rien** : il affiche les anchors et l'avg IoU, à recopier dans le YAML. Les anchors sont un hyperparamètre de l'expérience, pas un artefact régénéré silencieusement à chaque run.

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_kmeans_anchors.py` :

```python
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
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_kmeans_anchors.py
```

Attendu : `ModuleNotFoundError: No module named 'scripts'`.

- [ ] **Step 3: Écrire `scripts/kmeans_anchors.py`**

`scripts/__init__.py` reste vide (il rend le dossier importable comme `scripts.kmeans_anchors`).

```python
"""k-means a distance IoU sur les boites du dataset -> anchors.

    python -m scripts.kmeans_anchors --src "data/Self Driving Car/export" --k 5

Les anchors YOLOv2-VOC livres avec le TP ne collent pas a ce dataset : 88 % des
boites tombent sur un seul anchor (avg IoU 0,356). Un k-means mesure descend a
0,606, soit le niveau du papier YOLOv2, et rend les 5 anchors reellement utiles.

Le script n'ecrit rien : il affiche les anchors, a recopier dans le YAML de
l'experience. Les anchors sont un hyperparametre, pas un artefact regenere en
silence a chaque run.

    --anchors "0.42,0.88 1.03,1.43 ..."   evalue un jeu existant sans clusteriser
"""

import argparse
import os

import numpy as np

from config import Config
from data.prepare_selfdriving import STEM_PATTERN, variant


def iou_wh(boxes: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """IoU largeur/hauteur (boites supposees centrees) : (n,2) x (k,2) -> (n,k)."""
    inter = (np.minimum(boxes[:, None, 0], anchors[None, :, 0])
             * np.minimum(boxes[:, None, 1], anchors[None, :, 1]))
    union = (boxes[:, 0:1] * boxes[:, 1:2]) + (anchors[:, 0] * anchors[:, 1]) - inter
    return inter / np.maximum(union, 1e-9)


def avg_iou(boxes: np.ndarray, anchors: np.ndarray) -> float:
    """IoU moyenne entre chaque boite et son meilleur anchor."""
    return float(iou_wh(boxes, anchors).max(axis=1).mean())


def kmeans_iou(
    boxes: np.ndarray, k: int, seed: int = 0, max_iter: int = 300
) -> tuple[np.ndarray, float]:
    """k-means avec la distance 1 - IoU, comme YOLOv2.

    La distance euclidienne favoriserait les grosses boites : c'est l'IoU qui
    mesure ce que le reseau doit reellement predire.
    """
    if k > len(boxes):
        raise ValueError(f"k={k} depasse le nombre de boites ({len(boxes)})")

    rng = np.random.default_rng(seed)
    centres = boxes[rng.choice(len(boxes), k, replace=False)].astype(float)

    for _ in range(max_iter):
        nearest = iou_wh(boxes, centres).argmax(axis=1)
        moved = np.array([
            boxes[nearest == i].mean(axis=0) if np.any(nearest == i) else centres[i]
            for i in range(k)
        ])
        if np.allclose(moved, centres):
            break
        centres = moved

    centres = centres[np.argsort(centres[:, 0] * centres[:, 1])]
    return centres, avg_iou(boxes, centres)


def load_boxes(src: str, s: int, keep: str = "precise") -> np.ndarray:
    """Lit les (w, h) de tous les labels d'une variante, en unites de cellule."""
    boxes = []
    for name in sorted(os.listdir(src)):
        stem, ext = os.path.splitext(name)
        if ext != ".txt":
            continue
        match = STEM_PATTERN.match(stem)
        if match is None or (keep != "all" and variant(match["hash"]) != keep):
            continue
        with open(os.path.join(src, name)) as f:
            for line in f:
                values = line.split()
                if len(values) == 5:
                    boxes.append((float(values[3]) * s, float(values[4]) * s))
    if not boxes:
        raise ValueError(f"aucune boite trouvee dans {src} pour la variante {keep!r}")
    return np.array(boxes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="dossier export/ de Roboflow")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--k", type=int, default=None, help="defaut : cfg.b")
    parser.add_argument("--s", type=int, default=None, help="defaut : cfg.s")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=("precise", "quantized", "all"),
                        default="precise")
    parser.add_argument("--anchors", default=None,
                        help='evalue un jeu existant, ex "0.42,0.88 1.03,1.43"')
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    k = args.k or cfg.b
    s = args.s or cfg.s

    boxes = load_boxes(args.src, s, args.variant)
    print(f"{len(boxes)} boites, grille S={s}")
    print(f"actuels (config)  avg IoU {avg_iou(boxes, np.array(cfg.anchors)):.3f}")

    if args.anchors:
        candidate = np.array([[float(v) for v in pair.split(",")]
                              for pair in args.anchors.split()])
        print(f"candidats         avg IoU {avg_iou(boxes, candidate):.3f}")
        return

    anchors, score = kmeans_iou(boxes, k, args.seed)
    print(f"k-means (k={k})    avg IoU {score:.3f}")
    print("\nA recopier dans le YAML :\n\nanchors:")
    for w, h in anchors:
        print(f"  - [{w:.2f}, {h:.2f}]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_kmeans_anchors.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Reproduire les anchors de `configs/base.yaml`**

```bash
python -m scripts.kmeans_anchors --src "data/Self Driving Car/export"
```

Attendu :

```
97942 boites, grille S=16
actuels (config)  avg IoU 0.606
k-means (k=5)     avg IoU 0.606
anchors:
  - [0.42, 0.88]
  ...
```

Les deux lignes doivent coïncider : `configs/base.yaml` contient déjà ce résultat. Un écart signale que le k-means ou le chargement des boîtes diverge de ce qui a produit la spec — investiguer avant de continuer.

- [ ] **Step 6: Commit**

```bash
git add scripts/ tests/test_kmeans_anchors.py
git commit -m "feat: add IoU k-means anchor script with avg-IoU reporting"
```

---

### Task 15: `engine/metrics.py` — AP VOC, mAP par classe, precision/recall

**Files:**
- Create: `engine/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `Config` (2), `box_iou` (3), `yolo_eval` (5)
- Produces:
  - `Detections = NamedTuple(boxes: Tensor (n,4) coins, scores: Tensor (n,), classes: Tensor (n,))`
  - `GroundTruth = NamedTuple(boxes: Tensor (m,4) coins, classes: Tensor (m,))`
  - `match_detections(pred_boxes, pred_scores, gt_boxes, iou_threshold) -> np.ndarray` — `tp` binaire aligné sur les détections triées par score décroissant
  - `average_precision(tp: np.ndarray, n_gt: int) -> float`
  - `MeanAveragePrecision(cfg, iou_threshold=None)` — `.update(preds: list[Detections], truths: list[GroundTruth]) -> None`, `.compute() -> dict[str, float]`
  - `labels_to_ground_truth(labels: Tensor, cfg: Config) -> GroundTruth`
  - `predictions_to_detections(pred: Tensor, cfg: Config) -> list[Detections]` — décode un batch, en coordonnées **normalisées** (pas d'échelle image : la mAP est invariante à l'échelle et le dataset est carré)

Clés de `compute()` : `"mAP@0.5"`, `"precision"`, `"recall"`, puis `"AP/<classe>"` et `"n_gt/<classe>"` pour chaque classe.

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_metrics.py` :

```python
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
    assert out["mAP@0.5"] == pytest.approx(1.0)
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
    assert out["mAP@0.5"] == pytest.approx(1.0)  # moyenne sur car seulement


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
    gt = labels_to_ground_truth(torch.tensor([[1.0, 0.5, 0.5, 0.2, 0.4]]), CFG)
    assert gt.classes.tolist() == [1]
    assert torch.allclose(gt.boxes, torch.tensor([[0.4, 0.3, 0.6, 0.7]]), atol=1e-6)
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_metrics.py
```

Attendu : `ModuleNotFoundError: No module named 'engine.metrics'`.

- [ ] **Step 3: Écrire `engine/metrics.py`**

```python
"""Metriques de detection : AP par classe (protocole VOC) et mAP.

La val loss ne dit pas si le modele detecte quoi que ce soit : avec 1 280 anchors
par image dont ~1 273 vides, le terme noobj la domine, et elle peut baisser
regulierement pendant que rien n'est detecte. La mAP est la metrique qui repond
vraiment a la question.

Protocole, une classe a la fois :
  1. toutes les detections du dataset, triees par score decroissant
  2. matching greedy par IoU ; une verite terrain ne peut etre matchee qu'une fois
  3. precision/rappel cumules, AP par interpolation tous points (VOC 2010+ / COCO)
  4. une classe sans aucune verite terrain est EXCLUE de la moyenne : la compter 0
     ecraserait la mAP alors qu'elle ne mesure rien
"""

from typing import NamedTuple

import numpy as np
import torch

from config import Config
from yolo.boxes import box_iou, xywh_to_corners
from yolo.nms import yolo_eval


class Detections(NamedTuple):
    boxes: torch.Tensor    # (n, 4) coins, coordonnees normalisees
    scores: torch.Tensor   # (n,)
    classes: torch.Tensor  # (n,)


class GroundTruth(NamedTuple):
    boxes: torch.Tensor    # (m, 4) coins, coordonnees normalisees
    classes: torch.Tensor  # (m,)


def match_detections(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float,
) -> np.ndarray:
    """Matching greedy par score decroissant -> vecteur binaire tp.

    Une verite terrain deja matchee ne peut plus l'etre : une seconde detection
    sur le meme objet est un faux positif, pas un doublon gratuit.
    """
    order = torch.argsort(pred_scores, descending=True)
    tp = np.zeros(len(order), dtype=np.int64)
    if len(gt_boxes) == 0 or len(order) == 0:
        return tp

    ious = box_iou(pred_boxes[order], gt_boxes)  # (n, m)
    taken = torch.zeros(len(gt_boxes), dtype=torch.bool)
    for rank in range(len(order)):
        candidates = ious[rank].clone()
        candidates[taken] = -1.0
        best = int(candidates.argmax())
        if candidates[best] >= iou_threshold:
            tp[rank] = 1
            taken[best] = True
    return tp


def average_precision(tp: np.ndarray, n_gt: int) -> float:
    """AP VOC par interpolation tous points. `tp` est deja trie par score."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0

    true_positives = np.cumsum(tp)
    false_positives = np.cumsum(1 - tp)
    recall = true_positives / n_gt
    precision = true_positives / np.maximum(true_positives + false_positives, 1e-9)

    # enveloppe decroissante de la precision, puis aire sous la courbe
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    steps = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]).sum())


class MeanAveragePrecision:
    """Accumule des detections puis calcule AP par classe, mAP, precision, rappel."""

    def __init__(self, cfg: Config, iou_threshold: float | None = None) -> None:
        self.cfg = cfg
        self.iou_threshold = cfg.map_iou if iou_threshold is None else iou_threshold
        self._scores: list[list[float]] = [[] for _ in range(cfg.c)]
        self._tp: list[list[int]] = [[] for _ in range(cfg.c)]
        self._n_gt = [0] * cfg.c

    def update(self, preds: list[Detections], truths: list[GroundTruth]) -> None:
        for pred, truth in zip(preds, truths):
            for cls in range(self.cfg.c):
                gt_boxes = truth.boxes[truth.classes == cls]
                self._n_gt[cls] += len(gt_boxes)

                keep = pred.classes == cls
                if not bool(keep.any()):
                    continue
                boxes, scores = pred.boxes[keep], pred.scores[keep]
                tp = match_detections(boxes, scores, gt_boxes, self.iou_threshold)
                self._scores[cls].extend(scores.sort(descending=True).values.tolist())
                self._tp[cls].extend(tp.tolist())

    def compute(self) -> dict[str, float]:
        out: dict[str, float] = {}
        aps: list[float] = []
        total_tp = total_pred = total_gt = 0

        for cls, name in enumerate(self.cfg.classes):
            scores = np.array(self._scores[cls])
            tp = np.array(self._tp[cls], dtype=np.int64)
            if len(tp):  # re-trier : update() a concatene plusieurs images
                order = np.argsort(-scores, kind="stable")
                tp = tp[order]
                scores = scores[order]

            ap = average_precision(tp, self._n_gt[cls])
            out[f"AP/{name}"] = ap
            out[f"n_gt/{name}"] = float(self._n_gt[cls])
            if not np.isnan(ap):
                aps.append(ap)

            above = scores >= self.cfg.score_threshold
            total_tp += int(tp[above].sum()) if len(tp) else 0
            total_pred += int(above.sum())
            total_gt += self._n_gt[cls]

        out["mAP@0.5"] = float(np.mean(aps)) if aps else float("nan")
        out["precision"] = total_tp / total_pred if total_pred else 0.0
        out["recall"] = total_tp / total_gt if total_gt else 0.0
        return out


def labels_to_ground_truth(labels: torch.Tensor, cfg: Config) -> GroundTruth:
    """Labels YOLO bruts (n, 5) -> boites coins normalisees + classes."""
    if labels.numel() == 0:
        return GroundTruth(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))
    return GroundTruth(xywh_to_corners(labels[:, 1:5]), labels[:, 0].long())


def predictions_to_detections(pred: torch.Tensor, cfg: Config) -> list[Detections]:
    """Decode un batch en detections normalisees, avec les seuils d'EVALUATION.

    yolo_eval remet les boites a l'echelle image ; on lui passe (1, 1) pour
    rester en coordonnees normalisees, ce qui suffit a la mAP.

    Les seuils sont ceux d'evaluation, pas ceux d'inference : l'AP integre la
    courbe precision-rappel sur toute la plage de scores, la calculer sur des
    detections deja coupees a 0,3 la tronquerait a droite et la sous-estimerait.
    """
    detections = []
    for n in range(pred.shape[0]):
        scores, boxes, classes = yolo_eval(
            pred[n:n + 1], cfg, (1, 1),
            score_threshold=cfg.eval_score_threshold,
            max_boxes=cfg.eval_max_boxes,
        )
        detections.append(Detections(boxes, scores, classes))
    return detections
```

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_metrics.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Vérifier sur un modèle non entraîné**

```bash
python - <<'PY'
import torch
from config import Config
from engine.metrics import MeanAveragePrecision, labels_to_ground_truth, predictions_to_detections
from model.detector import TinyYOLO

cfg = Config()
torch.manual_seed(0)
model = TinyYOLO(cfg).eval()
with torch.no_grad():
    pred = model(torch.rand(2, 3, cfg.img_size, cfg.img_size))

metric = MeanAveragePrecision(cfg)
labels = torch.tensor([[1.0, 0.5, 0.5, 0.2, 0.2]])
metric.update(predictions_to_detections(pred, cfg),
              [labels_to_ground_truth(labels, cfg)] * 2)
out = metric.compute()
print("mAP", out["mAP@0.5"], "| AP/car", out["AP/car"], "| n_gt/car", out["n_gt/car"])
PY
```

Attendu : la chaîne tourne sans erreur, `n_gt/car` vaut 2, et la mAP est proche de 0 — un réseau non entraîné ne doit rien trouver. Une mAP élevée ici signalerait un bug de matching.

- [ ] **Step 6: Commit**

```bash
git add engine/metrics.py tests/test_metrics.py
git commit -m "feat: add VOC mAP with per-class AP, ground-truth counts and PR at threshold"
```

---

### Task 16: `engine/tracking.py` — dossier de run, TensorBoard, CSV

**Files:**
- Create: `engine/tracking.py`
- Test: `tests/test_tracking.py`

**Interfaces:**
- Consumes: `Config` (2)
- Produces:
  - `Tracker(cfg: Config, out_dir: str = "runs", force: bool = False)` — attribut `run_dir: str`
  - `.log_scalars(step: int, values: dict[str, float]) -> None` — écrit TensorBoard **et** une ligne de `metrics.csv`
  - `.log_images(step: int, tag: str, images: Tensor) -> None` — `(n, 3, H, W)` dans `[0,1]`
  - `.log_hparams(final: dict[str, float]) -> None`
  - `.close() -> None` ; utilisable comme context manager

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_tracking.py` :

```python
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
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_tracking.py
```

Attendu : `ModuleNotFoundError: No module named 'engine.tracking'`.

- [ ] **Step 3: Écrire `engine/tracking.py`**

```python
"""Suivi d'une experience : TensorBoard + fichiers bruts dans le dossier du run.

    runs/<name>_seed<seed>/
        events.out.tfevents.*   courbes et images (TensorBoard)
        config.yaml             le config resolu, pour rejouer le run
        metrics.csv             une ligne par epoch, lisible sans TensorBoard
        best.pt                 checkpoint, ecrit par engine/train.py

La redondance CSV / TensorBoard est voulue : le CSV s'ouvre dans pandas, se met
dans un rapport et se lit sur une machine sans TensorBoard.
"""

import csv
import os

import torch
from torch.utils.tensorboard import SummaryWriter

from config import Config


class Tracker:
    """Ecrit les metriques d'un run. Utilisable comme context manager."""

    def __init__(self, cfg: Config, out_dir: str = "runs", force: bool = False) -> None:
        self.cfg = cfg
        self.run_dir = os.path.join(out_dir, f"{cfg.name}_seed{cfg.seed}")

        if os.path.isdir(self.run_dir) and os.listdir(self.run_dir) and not force:
            raise FileExistsError(
                f"{self.run_dir} existe et n'est pas vide. Change `name` dans le "
                f"config, ou passe --force pour ecraser ce run."
            )
        os.makedirs(self.run_dir, exist_ok=True)

        cfg.to_yaml(os.path.join(self.run_dir, "config.yaml"))
        self.writer = SummaryWriter(self.run_dir)

        self._csv_path = os.path.join(self.run_dir, "metrics.csv")
        self._rows: list[dict[str, float]] = []
        self._columns: list[str] = []

    def log_scalars(self, step: int, values: dict[str, float]) -> None:
        for key, value in values.items():
            self.writer.add_scalar(key, value, step)

        self._rows.append({"epoch": step, **values})
        for key in values:
            if key not in self._columns:
                self._columns.append(key)
        self._flush_csv()

    def log_images(self, step: int, tag: str, images: torch.Tensor) -> None:
        """images : (n, 3, H, W) dans [0, 1]."""
        for index, image in enumerate(images):
            self.writer.add_image(f"{tag}/{index}", image, step)

    def log_hparams(self, final: dict[str, float]) -> None:
        """Alimente l'onglet HPARAMS : une ligne par run, triable par metrique."""
        hparams = {
            key: value
            for key, value in vars(self.cfg).items()
            if isinstance(value, (int, float, str, bool))
        }
        self.writer.add_hparams(hparams, {f"final/{k}": v for k, v in final.items()})

    def _flush_csv(self) -> None:
        """Reecrit le CSV en entier : une colonne peut apparaitre en cours de run."""
        with open(self._csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", *self._columns],
                                    restval="", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._rows)

    def close(self) -> None:
        self.writer.close()

    def __enter__(self) -> "Tracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
```

`_flush_csv` réécrit le fichier entier à chaque epoch. C'est volontaire : une colonne peut apparaître en cours de route (la mAP n'est calculée que sur les epochs d'évaluation), et un CSV de quelques dizaines de lignes se réécrit en microsecondes. Un `DictWriter` en append laisserait un en-tête incomplet.

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_tracking.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Commit**

```bash
git add engine/tracking.py tests/test_tracking.py
git commit -m "feat: add run tracker writing TensorBoard, resolved config and metrics.csv"
```

---

### Task 17: `engine/train.py` — seeding, dégel, scheduler, mAP, checkpoint

**Files:**
- Modify: `engine/train.py` (réécriture)
- Test: `tests/test_train.py` (créé)

**Interfaces:**
- Consumes: tout ce qui précède
- Produces:
  - `seed_everything(seed: int) -> None`
  - `build_optimizer(model: TinyYOLO, cfg: Config) -> torch.optim.Optimizer` — deux groupes : `head` à `lr`, `backbone` à `lr * backbone_lr_mult`
  - `build_scheduler(cfg, optimizer) -> tuple[object | None, bool]` — le booléen dit si le scheduler se pilote sur une métrique
  - `maybe_unfreeze(model: TinyYOLO, cfg: Config, epoch: int) -> bool`
  - `train_one_epoch(model, loader, criterion, optimizer, cfg) -> dict[str, float]`
  - `evaluate(model, loader, criterion, cfg, max_images: int | None) -> dict[str, float]`
  - `main() -> None`

- [ ] **Step 1: Écrire les tests qui échouent**

Créer `tests/test_train.py` :

```python
import pytest
import torch

from config import Config
from engine.train import (build_optimizer, build_scheduler, maybe_unfreeze,
                          seed_everything)
from model.detector import TinyYOLO

SMALL = dict(img_size=64, s=2)


def test_seed_everything_makes_runs_reproducible():
    seed_everything(0)
    a = torch.randn(5)
    seed_everything(0)
    assert torch.equal(a, torch.randn(5))


def test_optimizer_has_two_groups_with_the_right_ratio():
    cfg = Config(**SMALL, lr=1e-3, backbone_lr_mult=0.1)
    groups = build_optimizer(TinyYOLO(cfg), cfg).param_groups

    assert len(groups) == 2
    by_name = {g["name"]: g for g in groups}
    assert by_name["head"]["lr"] == pytest.approx(1e-3)
    assert by_name["backbone"]["lr"] == pytest.approx(1e-4)


def test_maybe_unfreeze_fires_once_at_the_right_epoch():
    cfg = Config(**SMALL, unfreeze_epoch=3)
    model = TinyYOLO(cfg)

    assert maybe_unfreeze(model, cfg, epoch=2) is False
    assert all(not p.requires_grad for p in model.backbone.layer4.parameters())

    assert maybe_unfreeze(model, cfg, epoch=3) is True
    assert all(p.requires_grad for p in model.backbone.layer4.parameters())

    assert maybe_unfreeze(model, cfg, epoch=4) is False  # deja fait


def test_maybe_unfreeze_never_fires_when_disabled():
    cfg = Config(**SMALL, unfreeze_epoch=None)
    model = TinyYOLO(cfg)
    assert not any(maybe_unfreeze(model, cfg, e) for e in range(1, 10))


def test_cosine_scheduler_warms_up_then_decays():
    cfg = Config(**SMALL, scheduler="cosine", warmup_epochs=2, epochs=10, lr=1e-3)
    optimizer = build_optimizer(TinyYOLO(cfg), cfg)
    scheduler, on_metric = build_scheduler(cfg, optimizer)

    assert on_metric is False
    seen = []
    for _ in range(cfg.epochs):
        seen.append(optimizer.param_groups[0]["lr"])
        scheduler.step()

    assert seen[0] < seen[2]                # warmup : le LR monte
    assert seen[2] == pytest.approx(1e-3, rel=1e-3)
    assert seen[-1] < seen[2]               # puis decroit


def test_plateau_scheduler_is_driven_by_a_metric():
    cfg = Config(**SMALL, scheduler="plateau")
    scheduler, on_metric = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))
    assert on_metric is True
    scheduler.step(0.3)  # accepte une metrique, ne leve pas


def test_scheduler_none_returns_nothing():
    cfg = Config(**SMALL, scheduler="none")
    scheduler, on_metric = build_scheduler(cfg, build_optimizer(TinyYOLO(cfg), cfg))
    assert scheduler is None and on_metric is False
```

- [ ] **Step 2: Lancer les tests pour les voir échouer**

```bash
pytest -q tests/test_train.py
```

Attendu : `ImportError: cannot import name 'seed_everything' from 'engine.train'`.

- [ ] **Step 3: Réécrire `engine/train.py`**

```python
"""Boucle d'entrainement : dataloaders, forward/loss/backward/step, mAP, checkpoint.

    python -m engine.train --config configs/base.yaml [--override cle=valeur ...]

Le checkpoint est selectionne sur la mAP, pas sur la val loss : avec 1 280
anchors par image dont la quasi-totalite sont vides, le terme noobj domine la
val loss, qui peut baisser pendant que le modele ne detecte rien.
"""

import argparse
import os
import random

import numpy as np
import torch
from torch.optim.lr_scheduler import (CosineAnnealingLR, LinearLR,
                                      ReduceLROnPlateau, SequentialLR, StepLR)
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import Config
from data.dataset import YoloDataset, yolo_collate
from engine.metrics import (MeanAveragePrecision, labels_to_ground_truth,
                            predictions_to_detections)
from engine.tracking import Tracker
from infer import draw
from model.detector import TinyYOLO
from yolo.loss import YoloLoss

TERMS = ("total", "coord", "obj", "noobj", "class")


def seed_everything(seed: int) -> None:
    """Sement random, numpy et torch.

    Sans ca, deux runs different par l'initialisation de la tete et l'ordre des
    batches : un ecart de mAP entre deux hyperparametres serait inattribuable.
    Le non-determinisme cuDNN residuel est accepte (le supprimer coute trop en
    vitesse) : deux runs identiques peuvent differer de quelques millemes.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % 2**32)


def build_loader(split: str, cfg: Config, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    return DataLoader(
        YoloDataset(split, cfg),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        collate_fn=yolo_collate,
        generator=generator,
        worker_init_fn=_worker_init,
    )


def build_optimizer(model: TinyYOLO, cfg: Config) -> torch.optim.Optimizer:
    """Deux groupes de LR, construits des le depart.

    Les parametres geles ont requires_grad=False, donc grad=None, et Adam les
    ignore. Les inclure maintenant evite de reconstruire l'optimiseur au degel,
    ce qui perdrait ses moments.
    """
    backbone = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone}
    head = [p for p in model.parameters() if id(p) not in backbone_ids]

    return torch.optim.Adam(
        [
            {"params": head, "lr": cfg.lr, "name": "head"},
            {"params": backbone, "lr": cfg.lr * cfg.backbone_lr_mult, "name": "backbone"},
        ],
        weight_decay=cfg.weight_decay,
    )


def build_scheduler(
    cfg: Config, optimizer: torch.optim.Optimizer
) -> tuple[object | None, bool]:
    """Retourne (scheduler, se_pilote_sur_une_metrique)."""
    if cfg.scheduler == "none":
        return None, False
    if cfg.scheduler == "plateau":
        return ReduceLROnPlateau(optimizer, mode="max", factor=cfg.gamma,
                                 patience=cfg.plateau_patience), True

    if cfg.scheduler == "step":
        main = StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.gamma)
    else:
        main = CosineAnnealingLR(optimizer, eta_min=cfg.lr_min,
                                 T_max=max(cfg.epochs - cfg.warmup_epochs, 1))

    if cfg.warmup_epochs <= 0:
        return main, False
    # Warmup : au premier batch la quasi-totalite des anchors sont "pas d'objet",
    # le gradient de noobj est enorme, et un LR plein pousse le reseau vers
    # l'optimum degenere "ne rien predire".
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=cfg.warmup_epochs)
    return SequentialLR(optimizer, [warmup, main], milestones=[cfg.warmup_epochs]), False


def maybe_unfreeze(model: TinyYOLO, cfg: Config, epoch: int) -> bool:
    """Degele les couches choisies a l'epoch prevue. Vrai si le degel a eu lieu."""
    if cfg.unfreeze_epoch is None or epoch != cfg.unfreeze_epoch:
        return False
    if not cfg.freeze_backbone:
        return False
    model.backbone.set_frozen(False, layers=cfg.unfreeze_layers)
    return True


def train_one_epoch(
    model: TinyYOLO,
    loader: DataLoader,
    criterion: YoloLoss,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
) -> dict[str, float]:
    model.train()
    sums = dict.fromkeys(TERMS, 0.0)

    for images, targets, _ in tqdm(loader, leave=False):
        images = images.to(cfg.device)
        targets = targets.to(cfg.device)

        optimizer.zero_grad()
        loss, terms = criterion(model(images), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # stabilise
        optimizer.step()

        weight = images.size(0)
        sums["total"] += loss.item() * weight
        for key, value in terms.items():
            sums[key] += value * weight

    n = len(loader.dataset)
    return {key: value / n for key, value in sums.items()}


@torch.no_grad()
def evaluate(
    model: TinyYOLO,
    loader: DataLoader,
    criterion: YoloLoss,
    cfg: Config,
    max_images: int | None = None,
) -> dict[str, float]:
    """Val loss decomposee + mAP. `max_images` limite le cout par epoch."""
    model.eval()
    sums = dict.fromkeys(TERMS, 0.0)
    metric = MeanAveragePrecision(cfg)
    seen = 0

    for images, targets, labels in loader:
        images = images.to(cfg.device)
        pred = model(images)
        loss, terms = criterion(pred, targets.to(cfg.device))

        weight = images.size(0)
        sums["total"] += loss.item() * weight
        for key, value in terms.items():
            sums[key] += value * weight

        metric.update(predictions_to_detections(pred.cpu(), cfg),
                      [labels_to_ground_truth(l, cfg) for l in labels])

        seen += weight
        if max_images is not None and seen >= max_images:
            break

    return {**{k: v / seen for k, v in sums.items()}, **metric.compute()}


def _sample_images(model: TinyYOLO, loader: DataLoader, cfg: Config, n: int = 8):
    """Grille d'images de val avec les boites predites, pour l'onglet IMAGES."""
    from PIL import Image

    model.eval()
    images, _, _ = next(iter(loader))
    images = images[:n]
    with torch.no_grad():
        pred = model(images.to(cfg.device)).cpu()

    drawn = []
    for index, detections in enumerate(predictions_to_detections(pred, cfg)):
        array = (images[index].permute(1, 2, 0).numpy() * 255).astype("uint8")
        pil = Image.fromarray(array)
        scale = torch.tensor([pil.width, pil.height, pil.width, pil.height])
        keep = detections.scores >= cfg.score_threshold
        pil = draw(pil, detections.scores[keep], detections.boxes[keep] * scale,
                   detections.classes[keep], cfg)
        drawn.append(torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).float() / 255)
    return torch.stack(drawn)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--override", nargs="*", default=[], metavar="CLE=VALEUR")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--force", action="store_true", help="ecrase un run existant")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config, args.override)
    seed_everything(cfg.seed)

    train_loader = build_loader("train", cfg, shuffle=True)
    val_loader = build_loader("val", cfg, shuffle=False)
    test_loader = build_loader("test", cfg, shuffle=False)

    model = TinyYOLO(cfg).to(cfg.device)
    criterion = YoloLoss(cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler, on_metric = build_scheduler(cfg, optimizer)

    best_map = -1.0
    with Tracker(cfg, out_dir=args.out_dir, force=args.force) as tracker:
        for epoch in range(1, cfg.epochs + 1):
            if maybe_unfreeze(model, cfg, epoch):
                print(f"epoch {epoch:3d} | degel de {', '.join(cfg.unfreeze_layers)}")

            train = train_one_epoch(model, train_loader, criterion, optimizer, cfg)
            scalars = {f"loss/train/{k}": v for k, v in train.items()}
            scalars["lr"] = optimizer.param_groups[0]["lr"]

            is_last = epoch == cfg.epochs
            val: dict[str, float] = {}
            if is_last or epoch % cfg.eval_every == 0:
                val = evaluate(model, val_loader, criterion, cfg, cfg.eval_max_images)
                scalars.update({f"loss/val/{k}": val[k] for k in TERMS})
                scalars.update({f"metrics/{k}": val[k]
                                for k in ("mAP@0.5", "precision", "recall")})
                scalars.update({k: v for k, v in val.items() if k.startswith("AP/")})

                print(f"epoch {epoch:3d} | train {train['total']:.4f} "
                      f"| val {val['total']:.4f} | mAP {val['mAP@0.5']:.4f} "
                      f"| recall {val['recall']:.4f}")

                if val["mAP@0.5"] > best_map:
                    best_map = val["mAP@0.5"]
                    torch.save(
                        {"model": model.state_dict(), "epoch": epoch,
                         "metrics": val, "config": cfg.to_dict()},
                        os.path.join(tracker.run_dir, "best.pt"),
                    )
                    print(f"            -> checkpoint sauve (mAP {best_map:.4f})")
            else:
                print(f"epoch {epoch:3d} | train {train['total']:.4f}")

            if epoch % cfg.log_images_every == 0:
                tracker.log_images(epoch, "val", _sample_images(model, val_loader, cfg))

            tracker.log_scalars(epoch, scalars)

            if scheduler is not None:
                scheduler.step(val["mAP@0.5"]) if on_metric and val else scheduler.step()

        # Le split test n'est touche qu'ici, une seule fois, avec le meilleur modele.
        model.load_state_dict(
            torch.load(os.path.join(tracker.run_dir, "best.pt"),
                       map_location=cfg.device)["model"]
        )
        test = evaluate(model, test_loader, criterion, cfg, max_images=None)
        print(f"\ntest | mAP {test['mAP@0.5']:.4f} | precision {test['precision']:.4f} "
              f"| recall {test['recall']:.4f}")
        for name in cfg.classes:
            print(f"  AP/{name:24s} {test[f'AP/{name}']:.4f}  "
                  f"({int(test[f'n_gt/{name}'])} objets)")

        with open(os.path.join(tracker.run_dir, "test_metrics.json"), "w") as f:
            import json
            json.dump(test, f, indent=2)
        tracker.log_hparams(test)


if __name__ == "__main__":
    main()
```

`cfg.to_dict()` n'existe pas encore : ajouter à `Config`, juste avant `to_yaml` :

```python
    def to_dict(self) -> dict[str, Any]:
        """Config serialisable, embarque dans le checkpoint."""
        data = asdict(self)
        data["anchors"] = [list(a) for a in self.anchors]
        data["classes"] = list(self.classes)
        data["unfreeze_layers"] = list(self.unfreeze_layers)
        return data
```

et simplifier `to_yaml` en `Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True))`.

- [ ] **Step 4: Lancer les tests**

```bash
pytest -q tests/test_train.py tests/test_config.py
```

Attendu : 100 % PASS.

- [ ] **Step 5: Entraînement de fumée, deux epochs sur un petit sous-ensemble**

```bash
python -m engine.train --config configs/base.yaml \
  --override name=smoke epochs=2 eval_max_images=64 batch_size=4 num_workers=0 \
  --out-dir /tmp/runs --force
```

Attendu : deux lignes `epoch`, un `test | mAP ...`, et dans `/tmp/runs/smoke_seed0/` : `config.yaml`, `metrics.csv` (2 lignes + en-tête), `best.pt`, `test_metrics.json`, un `events.out.tfevents.*`. La mAP sera proche de zéro — on teste la plomberie.

- [ ] **Step 6: Vérifier l'ouverture dans TensorBoard**

```bash
tensorboard --logdir /tmp/runs --port 6006
```

Attendu : les onglets SCALARS (avec `loss/train/noobj`, `metrics/mAP@0.5`, `lr`), IMAGES et HPARAMS sont peuplés. Fermer ensuite.

- [ ] **Step 7: Vérifier la suite complète**

```bash
pytest -q
```

Attendu : 100 % PASS.

- [ ] **Step 8: Commit**

```bash
git add engine/train.py tests/test_train.py config.py
git commit -m "feat: rewrite training loop with seeding, LR groups, unfreezing, mAP checkpointing"
```

---

### Task 18: `README.md` et notebook Colab

**Files:**
- Modify: `README.md`
- Modify: `notebooks/01_train_colab.ipynb`

**Interfaces:**
- Consumes: tout
- Produces: documentation cohérente avec l'état final

Le README décrit encore 8 classes COCO et BDD100K, tous deux disparus. Le notebook contient une `SyntaxError` cellule 14 (`sorted(glob.glob(...))[]`) et appelle `download_data`, supprimé en tâche 1.

- [ ] **Step 1: Réécrire `README.md`**

Sections à couvrir, dans cet ordre :

1. **Titre et résumé** — YOLOv2-lite, une échelle, grille `S=16`, `B=5` anchors, 11 classes du dataset Roboflow « Self Driving Car ». Backbone resnet18 pré-entraîné.
2. **Installation** — `pip install -r requirements.txt` puis `pytest -q`.
3. **Architecture** — le tableau des modules existant, avec `engine/metrics.py`, `engine/tracking.py`, `data/prepare_selfdriving.py` et `scripts/kmeans_anchors.py` ajoutés, et `data/download_data.py` retiré.
4. **Conventions** — image carrée 512 (taille native de l'export, aucun rééchantillonnage), boîtes normalisées, formules de décodage. Corriger `IMG_SIZE=608` → `512` et `S=19` → `16`.
5. **Données** — remplacer toute la section BDD100K par :

   ````markdown
   Le dataset est l'export Roboflow « Self Driving Car » (15 000 images 512×512,
   97 942 boîtes, format YOLO Darknet).

   L'export contient **deux variantes du même dataset**, distinguables par le
   format du hash dans `<id>_jpg.rf.<hash>.jpg` : `precise` (base62, 15 000
   images, coordonnées à pleine précision) et `quantized` (32 hex minuscules,
   14 800 images, coordonnées arrondies sur la grille 512×512). Seule `precise`
   est utilisée — l'autre n'apporte aucune scène nouvelle.

   ```bash
   python -m data.prepare_selfdriving --src "data/Self Driving Car/export"
   # -> data/dataset/{images,labels}/{train,val,test}  =  10 500 / 2 250 / 2 250

   # une fois le split verifie, liberer ~600 Mo :
   python -m data.prepare_selfdriving --purge-quantized --src "data/Self Driving Car/export"
   ```

   Le split est stratifié par combinaison de classes présentes et groupé par id
   de base, donc sans fuite entre splits. Il est rejouable : `split_manifest.json`
   enregistre l'assignation, la graine et les comptages.

   **Déséquilibre à connaître** : `car` représente 65,8 % des boîtes,
   `pedestrian` 11,0 %, et `trafficLight-YellowLeft` n'en compte que 14 au total
   (soit ~2 en val). L'AP de cette classe est du bruit statistique, pas une
   mesure — c'est pourquoi `n_gt/<classe>` est reporté à côté de chaque AP.
   ````

6. **Anchors** — expliquer qu'ils viennent d'un k-means sur le dataset, avec la commande et le gain mesuré (avg IoU 0,356 → 0,606 ; 88 % des boîtes tombaient sur un seul anchor avec les anchors VOC).
7. **Expériences** — nouvelle section, le cœur du changement :

   ````markdown
   Une expérience = un fichier YAML. `configs/base.yaml` porte toutes les
   valeurs par défaut ; les autres n'écrivent que leurs différences.

   ```bash
   python -m engine.train --config configs/base.yaml
   python -m engine.train --config configs/base.yaml --override name=lr3e4 lr=3e-4 epochs=30
   ```

   Chaque run écrit dans `runs/<name>_seed<seed>/` : `config.yaml` (rejouable),
   `metrics.csv`, `best.pt`, `test_metrics.json` et les événements TensorBoard.
   Le dossier refuse d'être écrasé sans `--force`.

   ```bash
   tensorboard --logdir runs
   ```

   - **SCALARS** : la loss décomposée en `coord`/`obj`/`noobj`/`class`, la mAP,
     l'AP par classe, le LR. Si `noobj` écrase les trois autres termes, ça se
     voit ici.
   - **IMAGES** : des images de val avec les boîtes prédites, toutes les
     `log_images_every` epochs.
   - **HPARAMS** : une ligne par run, triable par mAP finale. C'est le tableau
     de comparaison des expériences.

   Le checkpoint est sélectionné sur la **mAP**, pas sur la val loss : avec
   1 280 anchors par image dont la quasi-totalité sont vides, la val loss est
   dominée par le terme `noobj` et peut baisser pendant que rien n'est détecté.

   Le split **test** n'est évalué qu'une fois, à la fin, avec le meilleur
   checkpoint.
   ````

8. **Reproductibilité** — `cfg.seed` sème `random`, `numpy`, `torch` et les workers du DataLoader. Le non-déterminisme cuDNN résiduel reste : deux runs identiques peuvent différer de quelques millièmes de mAP. L'augmentation est déterministe par index d'image, donc identique à chaque epoch.
9. **Limites connues** — section honnête, à écrire telle quelle :

   ````markdown
   - **Détection mono-échelle.** Une seule grille `S=16`. Les objets dont le
     centre tombe dans la même cellule se disputent les 5 anchors ; au-delà,
     les boîtes sont perdues (44 sur 97 942 avec le repli d'anchor).
   - **`trafficLight-YellowLeft`** compte 14 instances : son AP n'est pas
     interprétable.
   - **Deux simplifications par rapport à YOLOv2** subsistent : la loss de
     coordonnées régresse `sqrt(w)`/`sqrt(h)` façon YOLOv1 plutôt que `tw`/`th`
     directement, et la normalisation de la loss se fait par image et non par
     objet.
   ````

- [ ] **Step 2: Réécrire le notebook**

Remplacer les cellules par la séquence suivante. Cellule 4 (`torchinfo`) supprimée : elle n'a pas de rôle dans le flux.

| # | Type | Contenu |
|---|---|---|
| 0 | markdown | titre, lien vers le README, rappel « Runtime > GPU (T4) » |
| 1 | code | `!git clone https://github.com/Arsenicophe/yolo_pytorch_tp.git` puis `%cd yolo_pytorch_tp` |
| 2 | code | `!pip -q install -r requirements.txt` |
| 3 | markdown | « Vérifier le code » |
| 4 | code | `!pytest -q` |
| 5 | markdown | « Données » — rappeler qu'il faut téléverser l'export Roboflow dans `data/` |
| 6 | code | `!python -m data.prepare_selfdriving --src "data/Self Driving Car/export"` |
| 7 | markdown | « Anchors (optionnel) » |
| 8 | code | `!python -m scripts.kmeans_anchors --src "data/Self Driving Car/export"` |
| 9 | markdown | « Entraîner » |
| 10 | code | `%load_ext tensorboard` puis `%tensorboard --logdir runs` |
| 11 | code | `!python -m engine.train --config configs/base.yaml --override epochs=30` |
| 12 | markdown | « Comparer deux expériences » |
| 13 | code | `!python -m engine.train --config configs/base.yaml --override name=lr3e4 lr=3e-4 epochs=30` — puis « recharge l'onglet HPARAMS » |
| 14 | markdown | « Tester sur une image » |
| 15 | code | voir ci-dessous |

Cellule 15, qui corrige la `SyntaxError` (`[]` → `[0]`) :

```python
import glob

import matplotlib.pyplot as plt

from config import Config
from infer import draw, load_model, predict

cfg = Config.from_yaml('configs/base.yaml')
model = load_model('runs/base_seed0/best.pt', cfg)

img_path = sorted(glob.glob('data/dataset/images/test/*.jpg'))[0]
pil, scores, boxes, classes = predict(model, img_path, cfg)
print(len(scores), 'detection(s)')

plt.figure(figsize=(8, 8))
plt.axis('off')
plt.imshow(draw(pil, scores, boxes, classes, cfg))
plt.show()
```

- [ ] **Step 3: Vérifier que le notebook est valide**

```bash
python -c "
import json
nb = json.load(open('notebooks/01_train_colab.ipynb'))
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code':
        continue
    src = ''.join(cell['source'])
    if src.lstrip().startswith(('!', '%')):
        continue
    compile(src, f'cell {i}', 'exec')
print('cellules code valides :', sum(c['cell_type'] == 'code' for c in nb['cells']))
"
```

Attendu : aucune `SyntaxError`.

- [ ] **Step 4: Vérifier que la doc ne mentionne plus rien de supprimé**

```bash
grep -rn "download_data\|BDD100K\|kagglehub\|608\|S=19\|stop_sign\|traffic_light\b" \
  README.md notebooks/01_train_colab.ipynb
```

Attendu : aucune sortie.

- [ ] **Step 5: Vérifier la suite complète une dernière fois**

```bash
pytest -q
grep -rn "from config import" --include='*.py' . | grep -v "import Config"
```

Attendu : 100 % PASS, et aucune constante de config importée nulle part.

- [ ] **Step 6: Commit**

```bash
git add README.md notebooks/01_train_colab.ipynb
git commit -m "docs: rewrite README and Colab notebook for the experiment workflow"
```

---

## Vérification finale

À faire après la tâche 18, avant de considérer le plan terminé.

- [ ] `pytest -q` : 100 % PASS
- [ ] `grep -rn "from config import" --include='*.py' . | grep -v "import Config"` : vide
- [ ] `grep -rn "download_data\|kagglehub" .` (hors `.git` et `docs/`) : vide
- [ ] `ls data/dataset/images/{train,val,test}` : 10 500 / 2 250 / 2 250 images
- [ ] `python -m scripts.kmeans_anchors --src "data/Self Driving Car/export"` : avg IoU config == avg IoU k-means == 0,606
- [ ] Un entraînement réel de 30 epochs tourne jusqu'au bout et écrit `test_metrics.json`
- [ ] TensorBoard affiche SCALARS, IMAGES et HPARAMS pour au moins deux runs
- [ ] `git status --short` : rien d'inattendu, dataset non suivi
