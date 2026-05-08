"""
Standard 2-D U-Net for multi-label brain tumour segmentation.

Input : (B, 4, H, W)  — four co-registered MRI modalities
Output: (B, 3, H, W)  — independent sigmoid probabilities for WT / TC / ET

Architecture follows Ronneberger et al. (2015) with BatchNorm added.
Spatial dimensions do not need to be a power of two; odd sizes are handled
by bilinear interpolation before the skip-connection concatenation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import IN_CHANNELS, NUM_CLASSES, UNET_FEATURES


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = IN_CHANNELS,
        num_classes: int = NUM_CLASSES,
        features: list = None,
    ):
        super().__init__()
        if features is None:
            features = UNET_FEATURES

        self.pool = nn.MaxPool2d(2)
        self.encoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()

        # Encoder path
        ch = in_channels
        for f in features:
            self.encoders.append(_DoubleConv(ch, f))
            ch = f

        # Bottleneck
        self.bottleneck = _DoubleConv(ch, ch * 2)
        ch = ch * 2

        # Decoder path
        for f in reversed(features):
            self.upsamples.append(nn.ConvTranspose2d(ch, f, kernel_size=2, stride=2))
            self.decoders.append(_DoubleConv(f * 2, f))
            ch = f

        self.head = nn.Conv2d(ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for up, dec, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)
            x = dec(x)

        return torch.sigmoid(self.head(x))
