"""Inference : detecte les objets sur une image et dessine les boites.

Usage :
    python infer.py --ckpt runs/base_seed0/best.pt --image data/dataset/images/test/000000.jpg
"""

import argparse

import torch
from PIL import Image

from config import Config
from model.detector import TinyYOLO
from yolo.nms import yolo_eval
from yolo.viz import draw, image_to_tensor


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
    x = image_to_tensor(resized).unsqueeze(0).to(cfg.device)

    scores, boxes, classes = yolo_eval(
        model(x), cfg, (pil.height, pil.width), score_threshold=score_threshold
    )
    return pil, scores.cpu(), boxes.cpu(), classes.cpu()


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
