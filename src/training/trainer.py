"""Training loop with validation, checkpointing, and CSV logging."""

import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from config import (
    CHECKPOINT_DIR,
    GRAD_CLIP,
    LOG_DIR,
    LR,
    LR_FACTOR,
    LR_PATIENCE,
    NUM_EPOCHS,
    WEIGHT_DECAY,
)
from src.training.metrics import evaluate

_CSV_FIELDS = ["epoch", "train_loss", "val_loss", "dice_WT", "dice_TC", "dice_ET", "dice_mean", "lr"]


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    run_name: str = "unet_baseline",
    num_epochs: int = NUM_EPOCHS,
) -> nn.Module:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", patience=LR_PATIENCE, factor=LR_FACTOR
    )

    best_ckpt = CHECKPOINT_DIR / f"{run_name}_best.pth"
    log_path = LOG_DIR / f"{run_name}.csv"
    best_dice = 0.0

    with open(log_path, "w", newline="") as log_f:
        writer = csv.DictWriter(log_f, fieldnames=_CSV_FIELDS)
        writer.writeheader()

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            train_loss = _train_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = evaluate(model, val_loader, criterion, device)
            scheduler.step(val_metrics["loss"])

            lr_now = optimizer.param_groups[0]["lr"]
            row = {
                "epoch":      epoch,
                "train_loss": f"{train_loss:.6f}",
                "val_loss":   f"{val_metrics['loss']:.4f}",
                "dice_WT":    f"{val_metrics['dice_WT']:.4f}",
                "dice_TC":    f"{val_metrics['dice_TC']:.4f}",
                "dice_ET":    f"{val_metrics['dice_ET']:.4f}",
                "dice_mean":  f"{val_metrics['dice_mean']:.4f}",
                "lr":         f"{lr_now:.2e}",
            }
            writer.writerow(row)
            log_f.flush()

            print(
                f"Epoch {epoch:03d}/{num_epochs}"
                f"  train {train_loss:.4f}"
                f"  val {val_metrics['loss']:.4f}"
                f"  WT {val_metrics['dice_WT']:.3f}"
                f"  TC {val_metrics['dice_TC']:.3f}"
                f"  ET {val_metrics['dice_ET']:.3f}"
                f"  mean {val_metrics['dice_mean']:.3f}"
                f"  lr {lr_now:.1e}"
                f"  {time.time()-t0:.0f}s"
            )

            if val_metrics["dice_mean"] > best_dice:
                best_dice = val_metrics["dice_mean"]
                torch.save(
                    {"epoch": epoch, "state_dict": model.state_dict(), "dice_mean": best_dice},
                    best_ckpt,
                )
                print(f"  -> Best checkpoint saved  (mean Dice = {best_dice:.4f})")

    print(f"\nTraining done.  Best mean Dice: {best_dice:.4f}  |  {best_ckpt}")
    return model
