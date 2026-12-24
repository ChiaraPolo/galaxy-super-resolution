#!/usr/bin/env python3
"""Compact residual convolutional neural network for galaxy super-resolution.

The input is a bicubic-upscaled image of shape (B, 3, H, W). The output
is the input plus a learned RGB residual, with no numerical clipping."""
from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Residual feature block: y = x + Conv(ReLU(Conv(x)))."""

    def __init__(self, channels: int):
        """Construct convolutional layers and initialize the final RGB correction to zero."""
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the learned correction to the input, preserving a global identity skip."""
        return x + self.residual(x)


class GalaxySRCNN(nn.Module):
    """I_SR = I_bicubic + R_theta(I_bicubic).

    Architectural hyperparameters:
      channels: number of feature maps (e.g. 32, 64)
      num_blocks: number of residual blocks (e.g. 2, 4, 6)
    """

    def __init__(self, channels: int = 64, num_blocks: int = 4):
        """Construct convolutional layers and initialize the final RGB correction to zero."""
        super().__init__()
        if channels < 1 or num_blocks < 1:
            raise ValueError("channels and num_blocks must be positive")

        self.head = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(channels, 3, kernel_size=3, padding=1)

        # At initialization, the network returns the bicubic input exactly.
        # Training subsequently learns a nonzero signed RGB correction.
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, bicubic: torch.Tensor) -> torch.Tensor:
        """Add the learned correction to the input, preserving a global identity skip."""
        features = self.head(bicubic)
        residual = self.tail(self.body(features))
        return bicubic + residual
