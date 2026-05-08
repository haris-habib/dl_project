"""
Loss functions for highly imbalanced binary segmentation.

Why Dice loss instead of cross-entropy alone?
  In BraTS, tumour voxels are < 5 % of the full volume.  A model that
  predicts all-background achieves > 95 % pixel accuracy while being
  completely useless.  Cross-entropy loss is dominated by background and
  drives the model toward this degenerate solution.

  Dice loss is region-overlap-based and scale-invariant: it penalises
  equally whether one foreground voxel or one million are missed.
  BCEDiceLoss combines both: BCE provides dense per-pixel gradients early
  in training; Dice steers the model toward correct region coverage.
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss averaged across all classes.

    Uses the soft (differentiable) Dice: intersection and union are computed
    on raw sigmoid probabilities, not hard thresholded predictions.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Sum over batch and spatial dims; keep class dim for per-class Dice.
        intersection = (preds * targets).sum(dim=(0, 2, 3))
        union = preds.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3))
        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice_per_class.mean()


class BCEDiceLoss(nn.Module):
    """Weighted sum of binary cross-entropy and soft Dice loss."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCELoss()
        self.dice = DiceLoss(smooth)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return (
            self.bce_weight * self.bce(preds, targets)
            + (1.0 - self.bce_weight) * self.dice(preds, targets)
        )
