"""Coarse segmentation networks returning logits and full-resolution features."""

import torch
from torch import nn
from torch.nn import functional as F


class _DoubleConv(nn.Sequential):
    """Two spatial convolutions with ReLU activations."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )


class _UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = _DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                          align_corners=False)
        return self.conv(torch.cat((skip, x), dim=1))


class CoarseUNet(nn.Module):
    """Binary U-Net returning one logit and 16 decoder features per pixel."""

    feature_channels = 16

    def __init__(self):
        super().__init__()
        self.enc1 = _DoubleConv(3, 16)
        self.enc2 = _DoubleConv(16, 32)
        self.enc3 = _DoubleConv(32, 64)
        self.enc4 = _DoubleConv(64, 128)
        self.bottleneck = _DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up4 = _UpBlock(256, 128, 128)
        self.up3 = _UpBlock(128, 64, 64)
        self.up2 = _UpBlock(64, 32, 32)
        self.up1 = _UpBlock(32, 16, self.feature_channels)
        self.head = nn.Conv2d(self.feature_channels, 1, kernel_size=1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected input shape (B, 3, H, W)")
        if min(x.shape[-2:]) < 16:
            raise ValueError("Input height and width must both be at least 16")
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        x = self.bottleneck(self.pool(e4))
        x = self.up4(x, e4)
        x = self.up3(x, e3)
        x = self.up2(x, e2)
        features = self.up1(x, e1)
        logits = self.head(features)
        return logits, features


class _StrongDoubleConv(nn.Sequential):
    """Two spatial convolutions, each followed by 8-group normalization."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(),
        )


class _StrongUpBlock(_UpBlock):
    """Decoder block with bilinear upsampling and group normalization."""

    def __init__(self, in_channels, skip_channels, out_channels):
        nn.Module.__init__(self)
        self.conv = _StrongDoubleConv(in_channels + skip_channels, out_channels)


class StrongCoarseUNet(CoarseUNet):
    """Group-normalized U-Net with a 16-channel full-resolution feature map."""

    def __init__(self):
        nn.Module.__init__(self)
        self.enc1 = _StrongDoubleConv(3, 32)
        self.enc2 = _StrongDoubleConv(32, 64)
        self.enc3 = _StrongDoubleConv(64, 128)
        self.enc4 = _StrongDoubleConv(128, 256)
        self.bottleneck = _StrongDoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.up4 = _StrongUpBlock(512, 256, 256)
        self.up3 = _StrongUpBlock(256, 128, 128)
        self.up2 = _StrongUpBlock(128, 64, 64)
        self.up1 = _StrongUpBlock(64, 32, self.feature_channels)
        self.head = nn.Conv2d(self.feature_channels, 1, kernel_size=1)
