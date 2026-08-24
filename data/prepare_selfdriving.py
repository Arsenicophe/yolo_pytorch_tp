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
    # str.islower() renvoie False sur une chaine sans caractere casse (ex: hash
    # entierement numerique) : elle serait alors prise pour "precise" a tort.
    # hash_str == hash_str.lower() est vrai aussi pour un hash tout en chiffres.
    if (len(hash_str) == 32 and hash_str == hash_str.lower()
            and all(c in "0123456789abcdef" for c in hash_str)):
        return "quantized"
    return "precise"


def index_export(src: str, cfg: Config, keep: str) -> dict[str, ExportItem]:
    """Indexe l'export, en ne gardant qu'une variante. Cle = id de base."""
    if keep not in ("precise", "quantized", "all"):
        raise ValueError(f"keep={keep!r} inconnu, attendu precise, quantized ou all")
    _check_labels_file(src, cfg)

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


def _check_labels_file(src: str, cfg: Config) -> None:
    path = os.path.join(src, "_darknet.labels")
    if not os.path.exists(path):
        raise FileNotFoundError(f"_darknet.labels introuvable dans {src}")
    with open(path) as f:
        found = tuple(f.read().split())
    expected = cfg.classes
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

    items = index_export(src, cfg, keep)
    if not items:
        raise ValueError(f"aucune image de variante {keep!r} trouvee dans {src}")
    assignment = split_ids(items, ratios, seed)

    shutil.rmtree(root, ignore_errors=True)  # garantit un dataset coherent
    for split in SPLITS:
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)

    place = shutil.copyfile if mode == "copy" else os.symlink
    stems: dict[str, str] = {}
    counts = dict.fromkeys(SPLITS, 0)
    # Index GLOBAL, pas un compteur par split : sinon train/000000.jpg et
    # val/000000.jpg partagent le meme stem "000000", et manifest["stems"]
    # (dict a plat) ecrase silencieusement l'un des deux base_id.
    for index, key in enumerate(sorted(assignment)):
        item, split = items[key], assignment[key]
        stem = f"{index:06d}"
        counts[split] += 1
        stems[stem] = item.base_id
        place(os.path.abspath(item.image), os.path.join(root, "images", split, stem + ".jpg"))
        if os.path.exists(item.label):
            place(os.path.abspath(item.label),
                  os.path.join(root, "labels", split, stem + ".txt"))
        else:
            open(os.path.join(root, "labels", split, stem + ".txt"), "w").close()

    manifest = {
        "variant": keep, "mode": mode, "seed": seed, "ratios": list(ratios),
        "counts": counts, "assignment": assignment, "stems": stems,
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
        # Meme garde que _classes_in : une image sans boite est un cas legitime
        # (cf docstring de split_ids), pas une erreur a faire remonter ici.
        if not os.path.exists(items[key].label):
            continue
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="dossier export/ de Roboflow")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("copy", "symlink"), default="copy")
    parser.add_argument("--variant", choices=("precise", "quantized", "all"),
                        default="precise")
    parser.add_argument("--purge-quantized", action="store_true",
                        help="supprime la variante quantifiee (apres un split verifie)")
    args = parser.parse_args()

    if args.purge_quantized:
        purge_quantized(args.src)
        return

    prepare(args.src, Config.from_yaml(args.config), tuple(args.ratios),
            args.seed, args.mode, args.variant)


if __name__ == "__main__":
    main()
