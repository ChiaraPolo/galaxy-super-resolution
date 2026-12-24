#!/usr/bin/env python3
"""Residual CNN for supervised galaxy image super-resolution.

Input: bicubic-upscaled RGB images with shape (B, 3, H, W).
Output: the input plus a learned RGB correction, with the same shape.

No clipping is applied to the model output; this matches the original
training and evaluation protocol. The CNN32 experiments explicitly pass
``channels=32``; the historical class default of 64 is retained here.
"""
from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Local residual block: output = input + Conv(ReLU(Conv(input))).

    Both convolutions preserve the channel count and spatial dimensions.
    There is no activation after the second convolution or the skip addition.
    """

    def __init__(self, channels: int):
        """Create two 3x3 convolutions with one intermediate ReLU."""
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the learned feature correction via a *local* identity skip."""
        return x + self.residual(x)


class GalaxySRCNN(nn.Module):
    """Predict an RGB residual to be added to bicubic interpolation.

    Model equation: I_SR = I_bicubic + R_theta(I_bicubic).

    Args:
        channels: Width of the hidden feature representation (e.g. 32 or 64).
        num_blocks: Number of local residual blocks (e.g. 2, 4 or 6).

    All 3x3 convolutions use stride 1 and padding 1, so no pooling or
    spatial downsampling occurs within the network.
    """

    def __init__(self, channels: int = 64, num_blocks: int = 4):
        """Build the network and zero-initialize only the final RGB layer."""
        super().__init__()
        if channels < 1 or num_blocks < 1:
            raise ValueError("channels and num_blocks must be positive")

        self.head = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(channels, 3, kernel_size=3, padding=1)

        # Zero-initialize the last RGB convolution *only*. Before training,
        # the predicted correction is zero and the output equals bicubic input.
        # These parameters are trainable and are updated during optimization.
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, bicubic: torch.Tensor) -> torch.Tensor:
        """Add the signed RGB correction using the *global* identity skip."""
        features = self.head(bicubic)
        residual = self.tail(self.body(features))
        return bicubic + residual
