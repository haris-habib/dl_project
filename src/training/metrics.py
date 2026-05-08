"""
Evaluation metrics.

dice_score   – per-class Dice on a single batch (used during training logging).
evaluate     – full-dataset Dice by accumulating intersection / union across
               all batches before dividing (correct dataset-level estimate).
"""

from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def dice_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Per-class Dice scores, shape (C,).

    preds:   (B, C, H, W) sigmoid probabilities
    targets: (B, C, H, W) binary ground truth
    """
    preds_bin = (preds > threshold).float()
    intersection = (preds_bin * targets).sum(dim=(0, 2, 3))
    union = preds_bin.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3))
    return (2.0 * intersection + smooth) / (union + smooth)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute val loss and dataset-level Dice for WT / TC / ET."""
    model.eval()
    total_loss = 0.0
    # Accumulate intersection and union across the entire dataset.
    total_inter = torch.zeros(3, device=device)
    total_union = torch.zeros(3, device=device)
    smooth = 1.0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        preds = model(images)
        total_loss += criterion(preds, targets).item()

        preds_bin = (preds > threshold).float()
        total_inter += (preds_bin * targets).sum(dim=(0, 2, 3))
        total_union += preds_bin.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3))

    dice = (2.0 * total_inter + smooth) / (total_union + smooth)
    return {
        "loss":      total_loss / max(len(loader), 1),
        "dice_WT":   dice[0].item(),
        "dice_TC":   dice[1].item(),
        "dice_ET":   dice[2].item(),
        "dice_mean": dice.mean().item(),
    }
