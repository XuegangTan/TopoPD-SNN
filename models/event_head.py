"""Lightweight spatial prediction of topology events from coarse features."""

import torch
from torch import nn


class TopologyEventHead(nn.Module):
    """Map features, P0 and uncertainty to raw (B, 1, H, W) event logits."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(18, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, features, p0, uncertainty):
        """Predict event logits from coarse features, vessel probabilities, and uncertainty."""
        for name, tensor, channels in (
            ("features", features, 16),
            ("p0", p0, 1),
            ("uncertainty", uncertainty, 1),
        ):
            if tensor.ndim != 4 or tensor.shape[1] != channels:
                raise ValueError(
                    "{} must have shape (B, {}, H, W); got {}".format(
                        name, channels, tuple(tensor.shape)
                    )
                )
        for name, tensor in (("p0", p0), ("uncertainty", uncertainty)):
            if (tensor.shape[0] != features.shape[0]
                    or tensor.shape[2:] != features.shape[2:]):
                raise ValueError(
                    "{} batch/H/W must match features; got {} vs {}".format(
                        name, tuple(tensor.shape), tuple(features.shape)
                    )
                )
        return self.net(torch.cat((features, p0, uncertainty), dim=1))
