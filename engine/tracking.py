"""Suivi d'une experience : TensorBoard + fichiers bruts dans le dossier du run.

    runs/<name>_seed<seed>/
        events.out.tfevents.*   courbes et images (TensorBoard)
        config.yaml             le config resolu, pour rejouer le run
        metrics.csv             une ligne par epoch, lisible sans TensorBoard
        best.pt                 checkpoint, ecrit par engine/train.py
        test_metrics.json       metriques du split test, ecrit par engine/train.py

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

        # Un run existant et non vide (config.yaml, checkpoint...) n'est ecrase
        # que sur demande explicite : c'est le moyen le plus simple de perdre
        # un resultat non reproductible.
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
        """Ecrit chaque scalaire dans TensorBoard et une ligne dans metrics.csv."""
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
        # add_hparams n'accepte que des scalaires ; classes/anchors/unfreeze_layers
        # (des tuples) sont donc exclus ici.
        hparams = {
            key: value
            for key, value in vars(self.cfg).items()
            if isinstance(value, (int, float, str, bool))
        }
        self.writer.add_hparams(hparams, {f"final/{k}": v for k, v in final.items()})

    def _flush_csv(self) -> None:
        """Reecrit le CSV en entier : une colonne peut apparaitre en cours de run."""
        # La mAP n'est calculee que sur les epochs d'evaluation : un DictWriter
        # en append laisserait un en-tete incomplet. Reecrire quelques dizaines
        # de lignes prend des microsecondes.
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
