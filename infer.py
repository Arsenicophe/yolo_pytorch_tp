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
    """Fait tourner le modele sur une image et renvoie les boites a l'echelle image."""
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
    """Dessine les boites et etiquettes sur l'image (in-place, renvoyee pour chainage)."""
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
