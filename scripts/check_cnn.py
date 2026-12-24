#!/usr/bin/env python3
"""Perform a lightweight data/model sanity check without training.

Verify tensor shapes, the parameter count, and exact bicubic equivalence
at initialization (the final convolution starts at zero). Example::

    python scripts/check_cnn.py --data data/TNG-RealSR --channels 32 --blocks 4"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from galaxy_dataset import GalaxySRDataset
from cnn_model import GalaxySRCNN


def main():
    """Print dataset shapes, parameter count and zero-residual initialization checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    args = parser.parse_args()

    torch.manual_seed(42)
    train_set = GalaxySRDataset(args.data, split="train")
    val_set = GalaxySRDataset(args.data, split="val")
    loader = DataLoader(train_set, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    print(f"Pairs: training={len(train_set)}, validation={len(val_set)}")
    print(f"Example filename: {batch['filename'][0]}")
    for name in ("lr", "bicubic", "hr"):
        arr = batch[name]
        print(f"{name:7s}: shape={tuple(arr.shape)}, dtype={arr.dtype}, range=[{arr.min():.4f}, {arr.max():.4f}]")

    model = GalaxySRCNN(channels=args.channels, num_blocks=args.blocks)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    model.eval()
    with torch.no_grad():
        prediction = model(batch["bicubic"])
        # The zero-initialized final convolution produces an initially zero residual.
        max_difference = (prediction - batch["bicubic"]).abs().max().item()
        initial_mse = torch.mean((prediction - batch["hr"]) ** 2).item()

    assert prediction.shape == batch["hr"].shape
    assert max_difference < 1e-7, "At initialization the CNN must equal the bicubic input"
    print(f"Trainable parameters: {num_parameters:,}")
    print(f"Output CNN: {tuple(prediction.shape)}")
    print(f"Maximum initial CNN vs. bicubic difference: {max_difference:.9f}")
    print(f"Initial MSE on this example (not a dataset mean): {initial_mse:.6f}")
    print("Checks passed: dataset and CNN are connected correctly.")
    print("No training performed: weights have not been updated.")


if __name__ == "__main__":
    main()
