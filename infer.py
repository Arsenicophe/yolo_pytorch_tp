"""Inference : detecte les objets sur une image et dessine les boites.

Usage :
    python infer.py --image data/dataset/images/val/00000.jpg
    python infer.py --image photo.jpg --ckpt model/checkpoints/best.pt --out sortie.jpg
"""

import argparse
import colorsys

import numpy as np
import torch
from PIL import Image, ImageDraw

from config import CLASSES, DEVICE, IMG_SIZE, IOU_THRESHOLD, SCORE_THRESHOLD
from model.detector import TinyYOLO
from yolo.nms import yolo_eval


def load_model(ckpt: str) -> TinyYOLO:
    model = TinyYOLO().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    return model


@torch.no_grad()
def predict(
    model: TinyYOLO,
    image_path: str,
    score_threshold: float = SCORE_THRESHOLD,
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[Image.Image, torch.Tensor, torch.Tensor, torch.Tensor]:
    pil = Image.open(image_path).convert("RGB")
    W, H = pil.width, pil.height

    resized = pil.resize((IMG_SIZE, IMG_SIZE))
    x = torch.from_numpy(np.asarray(resized)).permute(2, 0, 1).float().div(255.0)
    x = x.unsqueeze(0).to(DEVICE)

    pred = model(x)
    scores, boxes, classes = yolo_eval(
        pred, image_shape=(H, W),
        score_threshold=score_threshold, iou_threshold=iou_threshold,
    )
    return pil, scores.cpu(), boxes.cpu(), classes.cpu()


def _class_color(idx: int) -> tuple[int, int, int]:
    """Couleur distincte et deterministe par indice de classe (teinte espacee)."""
    h = (idx * 0.618) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw(
    pil: Image.Image, scores: torch.Tensor, boxes: torch.Tensor, classes: torch.Tensor
) -> Image.Image:
    d = ImageDraw.Draw(pil)
    for score, box, cls in zip(scores, boxes, classes):
        x1, y1, x2, y2 = [float(v) for v in box]
        color = _class_color(int(cls))
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        d.text((x1 + 2, max(0, y1 - 12)), f"{CLASSES[int(cls)]} {float(score):.2f}", fill=color)
    return pil


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--ckpt", default="model/checkpoints/best.pt")
    p.add_argument("--out", default="prediction.jpg")
    args = p.parse_args()

    model = load_model(args.ckpt)
    pil, scores, boxes, classes = predict(model, args.image)
    print(f"{len(scores)} objet(s) detecte(s)")
    draw(pil, scores, boxes, classes).save(args.out)
    print(f"resultat -> {args.out}")


if __name__ == "__main__":
    main()
