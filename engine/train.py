"""Boucle d'entrainement : dataloaders, forward/loss/backward/step, mAP, checkpoint.

    python -m engine.train --config configs/base.yaml [--override cle=valeur ...]

Le checkpoint est selectionne sur la mAP, pas sur la val loss : avec 1 280
anchors par image dont la quasi-totalite sont vides, le terme noobj domine la
val loss, qui peut baisser pendant que le modele ne detecte rien.
"""

import argparse
import json
import math
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.optim.lr_scheduler import (LambdaLR, LinearLR, ReduceLROnPlateau,
                                      SequentialLR, StepLR)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from data import SPLITS
from data.dataset import YoloDataset, yolo_collate
from engine.metrics import (MeanAveragePrecision, labels_to_ground_truth,
                            map_key, predictions_to_detections)
from engine.tracking import Tracker
from model.detector import TinyYOLO
from yolo.loss import YoloLoss
from yolo.viz import draw, image_to_tensor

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
        t_max = max(cfg.epochs - cfg.warmup_epochs, 1)
        floor = cfg.lr_min / cfg.lr  # lr_min exprime en fraction du LR de tete

        def cosine(epoch: int) -> float:
            """Facteur multiplicatif : preserve le ratio entre groupes de LR.

            CosineAnnealingLR interpole vers un eta_min scalaire PARTAGE par tous les
            groupes, ce qui ferait deriver le rapport backbone/tete vers 1 au fil du
            schedule. Un facteur multiplicatif s'applique a chaque initial_lr et garde
            le rapport constant.
            """
            progress = min(epoch / max(t_max, 1), 1.0)
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        main = LambdaLR(optimizer, lr_lambda=cosine)

    if cfg.warmup_epochs <= 0:
        return main, False
    # Warmup : au premier batch la quasi-totalite des anchors sont "pas d'objet",
    # le gradient de noobj est enorme, et un LR plein pousse le reseau vers
    # l'optimum degenere "ne rien predire".
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=cfg.warmup_epochs)
    return SequentialLR(optimizer, [warmup, main], milestones=[cfg.warmup_epochs]), False


def step_scheduler(scheduler: object, on_metric: bool, score: float | None) -> None:
    """Avance le scheduler d'une epoch, sans planter sur une epoch sans evaluation.

    `score` est None sur les epochs qui ne tombent pas sur `eval_every` : un
    scheduler pilote par metrique (plateau) n'a alors rien a consommer et doit
    rester immobile, jamais retomber sur `.step()` sans argument
    (ReduceLROnPlateau l'exige et leve sinon).
    """
    if on_metric:
        if score is not None:
            scheduler.step(score)
    else:
        scheduler.step()


def checkpoint_decision(score: float, best_map: float, ckpt_path: str) -> tuple[bool, float]:
    """Decide s'il faut sauver `best.pt` et quel `best_map` retenir ensuite.

    `score` (mAP) peut valoir nan quand aucune classe n'a de ground truth dans la
    tranche evaluee (`eval_max_images` petit) ; `nan > best_map` est toujours
    faux, donc ignorer ce cas laisserait potentiellement `best.pt` absent, et le
    rechargement final de `main()` leverait FileNotFoundError. Le premier
    checkpoint est donc ecrit inconditionnellement si aucun n'existe encore.
    """
    improved = not math.isnan(score) and score > best_map
    save = improved or not os.path.exists(ckpt_path)
    return save, (score if improved else best_map)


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
                      [labels_to_ground_truth(l) for l in labels])

        seen += weight
        if max_images is not None and seen >= max_images:
            break

    return {**{k: v / seen for k, v in sums.items()}, **metric.compute()}


def _sample_images(model: TinyYOLO, loader: DataLoader, cfg: Config, n: int = 8) -> torch.Tensor:
    """Dessine les boites predites sur n images de val, une par tag `add_image`
    (pas une grille unique), pour l'onglet IMAGES."""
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
        drawn.append(image_to_tensor(pil))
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
    key = map_key(cfg.map_iou)  # ex. "mAP@0.5" ; derive du seuil, jamais fige

    train_split, val_split, test_split = SPLITS
    train_loader = build_loader(train_split, cfg, shuffle=True)
    val_loader = build_loader(val_split, cfg, shuffle=False)
    test_loader = build_loader(test_split, cfg, shuffle=False)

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
            scalars.update({f"lr/{g['name']}": g["lr"] for g in optimizer.param_groups})

            is_last = epoch == cfg.epochs
            val: dict[str, float] = {}
            if is_last or epoch % cfg.eval_every == 0:
                val = evaluate(model, val_loader, criterion, cfg, cfg.eval_max_images)
                scalars.update({f"loss/val/{k}": val[k] for k in TERMS})
                scalars.update({f"metrics/{k}": val[k]
                                for k in (key, "precision", "recall")})
                scalars.update({k: v for k, v in val.items() if k.startswith("AP/")})

                print(f"epoch {epoch:3d} | train {train['total']:.4f} "
                      f"| val {val['total']:.4f} | mAP {val[key]:.4f} "
                      f"| recall {val['recall']:.4f}")

                score = val[key]
                ckpt_path = os.path.join(tracker.run_dir, "best.pt")
                save, best_map = checkpoint_decision(score, best_map, ckpt_path)
                if save:
                    torch.save(
                        {"model": model.state_dict(), "epoch": epoch,
                         "metrics": val, "config": cfg.to_dict()},
                        ckpt_path,
                    )
                    print(f"            -> checkpoint sauve (mAP {score:.4f})")
            else:
                print(f"epoch {epoch:3d} | train {train['total']:.4f}")

            if epoch % cfg.log_images_every == 0:
                tracker.log_images(epoch, val_split, _sample_images(model, val_loader, cfg))

            tracker.log_scalars(epoch, scalars)

            if scheduler is not None:
                step_scheduler(scheduler, on_metric, val.get(key))

        # Le split test n'est touche qu'ici, une seule fois, avec le meilleur modele.
        model.load_state_dict(
            torch.load(os.path.join(tracker.run_dir, "best.pt"),
                       map_location=cfg.device)["model"]
        )
        test = evaluate(model, test_loader, criterion, cfg, max_images=None)
        print(f"\ntest | mAP {test[key]:.4f} | precision {test['precision']:.4f} "
              f"| recall {test['recall']:.4f}")
        for name in cfg.classes:
            print(f"  AP/{name:24s} {test[f'AP/{name}']:.4f}  "
                  f"({int(test[f'n_gt/{name}'])} objets)")

        with open(os.path.join(tracker.run_dir, "test_metrics.json"), "w") as f:
            json.dump(test, f, indent=2)
        tracker.log_hparams(test)


if __name__ == "__main__":
    main()
