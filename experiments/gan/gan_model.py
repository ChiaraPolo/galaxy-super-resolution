#!/usr/bin/env python3
"""Define the conditional PatchGAN discriminator for exploratory experiments.

The main project results are based on MSE-trained residual CNNs."""
from __future__ import annotations

from torch import nn
import torch


class ConditionalPatchDiscriminator(nn.Module):
    """Classify paired (bicubic, target-or-generated) 192x192 RGB patches.

    The two RGB inputs are concatenated to six channels; stride-2 layers
    produce a grid of real/fake logits rather than one global decision.
    """
    def __init__(self, base_channels: int = 16):
        """Construct the conditional discriminator with four convolutions."""
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be positive")
        c = base_channels
        self.net = nn.Sequential(
            nn.Conv2d(6, c, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, 2 * c, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(2 * c, 4 * c, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(4 * c, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, bicubic: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """Compute conditional real/fake patch logits from a paired input."""
        if bicubic.shape != candidate.shape:
            raise ValueError(f"Input shapes differ: {bicubic.shape} vs {candidate.shape}")
        return self.net(torch.cat((bicubic, candidate), dim=1))
