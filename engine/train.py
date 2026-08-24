"""Boucle d'entrainement : dataloaders, forward/loss/backward/step, checkpoint."""

import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import BATCH_SIZE, DEVICE, EPOCHS, LR, Config
from data.dataset import YoloDataset, yolo_collate
from model.detector import TinyYOLO
from yolo.loss import YoloLoss

CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "model", "checkpoints")


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    model.train()
    running = 0.0
    for images, targets, _ in tqdm(loader, leave=False):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        pred = model(images)
        loss, _ = criterion(pred, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # stabilise l'entrainement
        optimizer.step()

        running += loss.item() * images.size(0)
    return running / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: str,
) -> float:
    model.eval()
    running = 0.0
    for images, targets, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        loss, _ = criterion(model(images), targets)
        running += loss.item() * images.size(0)
    return running / len(loader.dataset)


def main() -> None:
    device = DEVICE
    cfg = Config()
    train_loader = DataLoader(
        YoloDataset("train", cfg), batch_size=BATCH_SIZE, shuffle=True, num_workers=2,
        collate_fn=yolo_collate,
    )
    val_loader = DataLoader(
        YoloDataset("val", cfg), batch_size=BATCH_SIZE, shuffle=False, num_workers=2,
        collate_fn=yolo_collate,
    )

    model = TinyYOLO(cfg).to(device)
    criterion = YoloLoss(cfg)
    params = [p for p in model.parameters() if p.requires_grad]  # backbone gele -> exclu
    optimizer = torch.optim.Adam(params, lr=LR)

    os.makedirs(CKPT_DIR, exist_ok=True)
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = evaluate(model, val_loader, criterion, device)
        print(f"epoch {epoch:3d} | train {tr:.4f} | val {va:.4f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, "best.pt"))
            print(f"           -> checkpoint sauve (val {va:.4f})")


if __name__ == "__main__":
    main()
