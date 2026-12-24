#!/usr/bin/env python3
"""Exploratory CNN training with an additional gradient-based loss.

This experiment is separate from the primary MSE-only CNN analysis.
It is retained for transparency and historical reproducibility."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
import sys

# Allow direct execution from the repository root without installing a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from galaxy_dataset import GalaxySRDataset
from cnn_model import GalaxySRCNN
from train_cnn import choose_device, validate_epoch, evaluate_and_save, plot_history


class SmoothedGradientL1(nn.Module):
    """Mean absolute error of Dx, Dy after Gaussian smoothing (RGB, full image).

    Centered finite differences, ignoring a 1-pixel border, after reflect-pad
    Gaussian smoothing. Both target and prediction use the same operation.
    Differentiable with respect to the predicted image.
    """
    def __init__(self, sigma: float = 1.0):
        """Initialize the module and its learnable layers or dataset metadata."""
        super().__init__()
        if sigma <= 0:
            raise ValueError("sigma deve essere positivo")
        p = max(1, int(np.ceil(3 * sigma)))
        axis = torch.arange(-p, p + 1, dtype=torch.float32)
        g = torch.exp(-0.5 * (axis / sigma).square())
        g /= g.sum()
        kernel2 = torch.outer(g, g)
        self.register_buffer("kernel", kernel2[None, None].repeat(3, 1, 1, 1))
        self.pad = p

    def gradient(self, image: torch.Tensor):
        """Compute the finite-difference image gradient for the exploratory loss."""
        smoothed = F.conv2d(
            F.pad(image, (self.pad,) * 4, mode="reflect"),
            self.kernel.to(dtype=image.dtype), groups=3,
        )
        gx = (smoothed[:, :, 1:-1, 2:] - smoothed[:, :, 1:-1, :-2]) * 0.5
        gy = (smoothed[:, :, 2:, 1:-1] - smoothed[:, :, :-2, 1:-1]) * 0.5
        return gx, gy

    def forward(self, prediction: torch.Tensor, target: torch.Tensor):
        """Combine MSE with a weighted spatial-gradient reconstruction penalty."""
        px, py = self.gradient(prediction)
        tx, ty = self.gradient(target)
        return 0.5 * ((px - tx).abs().mean() + (py - ty).abs().mean())


def train_epoch(model, loader, optimizer, mse_criterion, grad_criterion,
                grad_weight, device, limit):
    """Run one epoch of mini-batch optimization and return mean training loss."""
    model.train()
    sums = np.zeros(3, dtype=np.float64)
    nimages = 0
    for i, batch in enumerate(loader, 1):
        inp = batch["bicubic"].to(device, non_blocking=True)
        target = batch["hr"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        pred = model(inp)
        mse = mse_criterion(pred, target)
        if grad_weight > 0:
            grad_loss = grad_criterion(pred, target)
            loss = mse + grad_weight * grad_loss
        else:
            grad_loss = mse.new_zeros(())
            loss = mse
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        b = inp.shape[0]
        sums += np.array([mse.item(), grad_loss.item(), loss.item()]) * b
        nimages += b
        if limit is not None and i >= limit:
            break
    return sums / nimages


def main():
    """Parse command-line options and run the complete analysis workflow."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("risultati_cnn_grad01"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-weight", type=float, default=0.1,
                        help="lambda nella loss MSE + lambda*GradL1 (default 0.1)")
    parser.add_argument("--grad-sigma", type=float, default=1.0,
                        help="Gaussian smoothing prima del gradiente, in pixel")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    args = parser.parse_args()
    if (args.batch_size < 1 or args.epochs < 1 or args.lr <= 0 or
        args.grad_weight < 0 or args.grad_sigma <= 0 or args.num_workers < 0 or
        args.channels < 1 or args.blocks < 1):
        parser.error("I valori numerici devono essere nei rispettivi intervalli validi")
    for n in [args.max_train_batches, args.max_val_batches]:
        if n is not None and n < 1:
            parser.error("max-*-batches deve essere positivo")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        print(f"CUDA GPU: {torch.cuda.get_device_name(0)}")
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    train_set = GalaxySRDataset(args.data, "train")
    val_set = GalaxySRDataset(args.data, "val")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model = GalaxySRCNN(channels=args.channels, num_blocks=args.blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse_criterion = nn.MSELoss()
    grad_criterion = SmoothedGradientL1(args.grad_sigma).to(device)
    print(f"Training pairs={len(train_set)} | validation={len(val_set)}")
    print(f"CNN: channels={args.channels}, blocks={args.blocks}, parametri={sum(p.numel() for p in model.parameters()):,}")
    print(f"Epochs={args.epochs} batch={args.batch_size} lr={args.lr:g} seed={args.seed}")
    print(f"TRAIN LOSS = MSE + {args.grad_weight:g} * GradientL1(sigma={args.grad_sigma:g}, immagine intera)")
    print("CHECKPOINT selezionato sulla MSE di validation, metrics are NOT clipped.")
    if args.max_train_batches or args.max_val_batches:
        print("*** DRY-RUN MODE: limited batches, results are NOT scientific ***")
    (out / "configurazione.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n",
        encoding="utf-8")

    best_mse = float("inf")
    best_epoch = None
    ckpt_path = out / "best_cnn.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        train_mse, train_grad, train_total = train_epoch(
            model, train_loader, optimizer, mse_criterion, grad_criterion,
            args.grad_weight, device, args.max_train_batches)
        val_mse, val_psnr = validate_epoch(model, val_loader, device, args.max_val_batches)
        history.append(dict(epoch=epoch, train_mse=train_mse,
                            train_grad_l1=train_grad, train_total_loss=train_total,
                            val_mse=val_mse, val_psnr_db=val_psnr))
        marker = ""
        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            torch.save({"state_dict": model.state_dict(), "channels": args.channels,
                        "blocks": args.blocks, "epoch": epoch, "val_mse": val_mse,
                        "grad_weight": args.grad_weight, "grad_sigma": args.grad_sigma}, ckpt_path)
            marker = " [best]"
        print(f"Epoch {epoch:2d}/{args.epochs} | train MSE={train_mse:.6f} "
              f"| train gradL1={train_grad:.6f} | train loss={train_total:.6f} "
              f"| val MSE={val_mse:.6f} | val PSNR={val_psnr:.3f} dB{marker}", flush=True)

    with (out / "storia_training.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, out)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    print(f"\nBest model: epoch {best_epoch} | val MSE={best_mse:.6f}")
    evaluate_and_save(model, val_loader, device, out, args.max_val_batches)
    print(f"Results saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
