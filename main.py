"""
Entry point for the BraTS 2020 U-Net baseline.

Usage
-----
First run (builds the tumour-slice index, then trains):
    python main.py

Skip indexing if data/processed/index.pkl already exists:
    python main.py --skip-preprocess

Use BCE+Dice combined loss:
    python main.py --loss bce_dice

Custom run name (controls checkpoint / log file names):
    python main.py --run-name my_experiment

Resume from a checkpoint:
    python main.py --skip-preprocess --resume checkpoints/unet_baseline_best.pth
"""

import argparse

import torch

from config import IN_CHANNELS, NUM_CLASSES, NUM_EPOCHS, UNET_FEATURES
from src.data.dataset import build_loaders
from src.data.preprocess import build_index
from src.models.unet import UNet
from src.training.losses import BCEDiceLoss, DiceLoss
from src.training.trainer import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BraTS 2020 U-Net baseline")
    p.add_argument("--skip-preprocess", action="store_true",
                   help="Skip index building (use existing data/processed/index.pkl)")
    p.add_argument("--loss",    choices=["dice", "bce_dice"], default="dice")
    p.add_argument("--run-name", default="unet_baseline")
    p.add_argument("--epochs",  type=int, default=NUM_EPOCHS)
    p.add_argument("--resume",  type=str, default=None,
                   help="Path to checkpoint .pth to resume from")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cpu":
        print("  Warning: training on CPU will be very slow. A CUDA GPU is strongly recommended.")

    # ── 1. Build slice index ─────────────────────────────────────────────────
    paths = None if args.skip_preprocess else build_index()

    # ── 2. Data loaders ──────────────────────────────────────────────────────
    train_loader, val_loader = build_loaders(paths=paths)

    # ── 3. Model ─────────────────────────────────────────────────────────────
    model = UNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, features=UNET_FEATURES).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"U-Net parameters: {n_params:,}")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Resumed from {args.resume}  (epoch {ckpt['epoch']}, Dice {ckpt['dice_mean']:.4f})")

    # ── 4. Loss ──────────────────────────────────────────────────────────────
    criterion = DiceLoss() if args.loss == "dice" else BCEDiceLoss()
    print(f"Loss: {criterion.__class__.__name__}")

    # ── 5. Train ─────────────────────────────────────────────────────────────
    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        run_name=args.run_name,
        num_epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
