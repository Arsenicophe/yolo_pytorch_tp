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
