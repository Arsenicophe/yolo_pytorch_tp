"""Boucle d'entrainement.

Fourni : dataloaders, optimizer, sauvegarde du meilleur checkpoint, affichage.
A completer : le coeur d'un pas d'entrainement (forward -> loss -> backward -> step)
et le calcul de la loss de validation.
"""

import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import BATCH_SIZE, LR, EPOCHS, DEVICE
from data.dataset import YoloDataset
from model.detector import TinyYOLO
from yolo.loss import YoloLoss

CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "model", "checkpoints")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running = 0.0
    for images, targets in tqdm(loader, leave=False):
        images = images.to(device)
        targets = targets.to(device)

        # TODO(1): un pas d'entrainement complet
        #   optimizer.zero_grad()
        #   pred = model(images)
        #   loss = criterion(pred, targets)
        #   loss.backward()
        #   torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # stabilise l'entrainement
        #   optimizer.step()
        raise NotImplementedError

        running += loss.item() * images.size(0)
    return running / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running = 0.0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        # TODO(2): pred = model(images) ; loss = criterion(pred, targets)
        raise NotImplementedError
        running += loss.item() * images.size(0)
    return running / len(loader.dataset)


def main():
    device = DEVICE
    train_ds = YoloDataset("train")
    val_ds = YoloDataset("val")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = TinyYOLO().to(device)
    criterion = YoloLoss()
    # n'optimise que les parametres entrainables (backbone gele -> exclu)
    params = [p for p in model.parameters() if p.requires_grad]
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
