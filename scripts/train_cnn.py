#!/usr/bin/env python3
"""Train a supervised residual CNN on the TNG-RealSR training split.

Use RGB mean squared error, Adam optimization, and validation-MSE
checkpoint selection. The test split is never read. Example::

    python scripts/train_cnn.py --data data/TNG-RealSR --out outputs/cnn32 \
        --channels 32 --blocks 4 --batch-size 2 --epochs 20 --lr 1e-4

For a short technical check, use --max-train-batches and --max-val-batches.
Partial-run metrics must not be interpreted as scientific results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch import nn
from torch.utils.data import DataLoader

from galaxy_dataset import GalaxySRDataset
from cnn_model import GalaxySRCNN


def choose_device(name: str) -> torch.device:
    """Select the requested CPU or CUDA device, validating CUDA availability."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available: try --device cpu")
    return torch.device("cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu")


def train_epoch(model, loader, optimizer, criterion, device, limit):
    """Run one epoch of mini-batch optimization and return mean training loss."""
    model.train()
    sum_losses = 0.0
    num_images = 0
    for n, batch in enumerate(loader, start=1):
        x = batch["bicubic"].to(device, non_blocking=True)
        target = batch["hr"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        loss = criterion(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        count = x.shape[0]
        sum_losses += loss.item() * count
        num_images += count
        if limit is not None and n >= limit:
            break
    return sum_losses / num_images


@torch.no_grad()
def validate_epoch(model, loader, device, limit):
    """Evaluate an unmodified model on validation data without gradients."""
    model.eval()
    mse_sum = 0.0
    psnr_sum = 0.0
    num_images = 0
    for n, batch in enumerate(loader, start=1):
        x = batch["bicubic"].to(device, non_blocking=True)
        target = batch["hr"].to(device, non_blocking=True)
        pred = model(x)
        # Compute MSE and PSNR per image before averaging across the split.
        mse_per_image = (pred - target).square().mean(dim=(1, 2, 3))
        psnr_per_image = -10.0 * torch.log10(mse_per_image.clamp_min(1e-12))
        mse_sum += mse_per_image.sum().item()
        psnr_sum += psnr_per_image.sum().item()
        num_images += x.shape[0]
        if limit is not None and n >= limit:
            break
    return mse_sum / num_images, psnr_sum / num_images


def image_metrics(image: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    """Calculate pixel MSE, per-image PSNR, and RGB SSIM without clipping.

    Both inputs are HWC RGB intensities normalized by 255. This evaluation
    does not clamp predicted values to the nominal [0, 1] input interval.
    """
    delta = image.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(delta * delta))
    psnr = float("inf") if mse == 0 else float(-10.0 * np.log10(mse))
    ssim = float(structural_similarity(reference, image, channel_axis=2, data_range=1.0))
    return mse, psnr, ssim


def to_hwc(tensor: torch.Tensor) -> np.ndarray:
    """Convert a CHW PyTorch tensor to a CPU NumPy HWC array."""
    return tensor.detach().cpu().permute(1, 2, 0).numpy()


@torch.no_grad()
def evaluate_and_save(model, loader, device, out: Path, limit):
    """Calculate per-image metrics and write validation tables and figures."""
    model.eval()
    rows = []
    examples = []
    for n, batch in enumerate(loader, start=1):
        x = batch["bicubic"].to(device, non_blocking=True)
        pred = model(x).cpu()
        target = batch["hr"]
        baseline = batch["bicubic"]
        for k, filename in enumerate(batch["filename"]):
            hr = to_hwc(target[k])
            bic = to_hwc(baseline[k])
            cnn = to_hwc(pred[k])
            bic_mse, bic_psnr, bic_ssim = image_metrics(bic, hr)
            cnn_mse, cnn_psnr, cnn_ssim = image_metrics(cnn, hr)
            rows.append({
                "filename": filename,
                "bicubic_mse": bic_mse, "bicubic_psnr_db": bic_psnr, "bicubic_ssim": bic_ssim,
                "cnn_mse": cnn_mse, "cnn_psnr_db": cnn_psnr, "cnn_ssim": cnn_ssim,
            })
            if len(examples) < 3:
                examples.append((filename, bic, cnn, hr))
        if limit is not None and n >= limit:
            break

    with (out / "metriche_val_per_immagine.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"Validation-set evaluation: {len(rows)} images",
             "RGB values normalized by 255; metrics are NOT clipped; SSIM RGB channel_axis=2, data_range=1.",
             "Standard deviations across images: ddof=1."]
    if limit is not None:
        lines.append("WARNING: PARTIAL EVALUATION, TECHNICAL SMOKE TEST ONLY. Do not compare with the full baseline!")
    for prefix, title in (("bicubic", "BICUBIC"), ("cnn", "CNN")):
        lines.append(f"\n{title}")
        for name in ("mse", "psnr_db", "ssim"):
            vals = np.asarray([r[f"{prefix}_{name}"] for r in rows])
            lines.append(f"  {name:8s}: mean={vals.mean():.6f} | std={vals.std(ddof=1) if len(vals)>1 else 0:.6f} | median={np.median(vals):.6f}")
    lines.append(f"\nDelta mean PSNR (CNN-bicubic): {np.mean([r['cnn_psnr_db']-r['bicubic_psnr_db'] for r in rows]):+.4f} dB")
    summary = "\n".join(lines) + "\n"
    (out / "riepilogo_val.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)

    fig, axes = plt.subplots(len(examples), 3, figsize=(10, 3.3 * len(examples)), squeeze=False)
    for i, (filename, bic, cnn, hr) in enumerate(examples):
        for j, (img, title) in enumerate(zip((bic, cnn, hr), ("Bicubic", "CNN", "HR target"))):
            axes[i, j].imshow(np.clip(img, 0, 1))  # Clip only when displaying RGB images.
            axes[i, j].set_title(f"{title}" if i == 0 else "")
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(filename, fontsize=9)
    fig.suptitle("Validation examples (first three images in alphabetical order)")
    fig.tight_layout()
    fig.savefig(out / "esempi_cnn.png", dpi=160)
    plt.close(fig)


def plot_history(history, out: Path):
    """Plot training and validation metrics as a function of epoch."""
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_mse"] for row in history], "o-", label="Training MSE")
    axes[0].plot(epochs, [row["val_mse"] for row in history], "o-", label="Validation MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[0].grid(alpha=.25)
    axes[1].plot(epochs, [row["val_psnr_db"] for row in history], "o-")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PSNR mean validation (dB)")
    axes[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "curve_training.png", dpi=160)
    plt.close(fig)


def main():
    """Train with MSE, select the lowest-validation-MSE checkpoint, and report it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("risultati_cnn_base"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=None, help="Debug only: limit training batches per epoch")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Debug only: limit validation batches")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.lr <= 0 or args.num_workers < 0:
        parser.error("batch-size, epochs and lr must be positive; num-workers nonnegative")
    for flag in (args.max_train_batches, args.max_val_batches):
        if flag is not None and flag < 1:
            parser.error("max-*-batches must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        print(f"CUDA GPU: {torch.cuda.get_device_name(0)} | compute capability: {torch.cuda.get_device_capability(0)}")
    else:
        print("Device: CPU")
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
    criterion = nn.MSELoss()
    print(f"Training pairs={len(train_set)} | validation={len(val_set)}")
    print(f"CNN: {args.channels} channels, {args.blocks} blocks | parameters={sum(p.numel() for p in model.parameters()):,}")
    print(f"Epochs={args.epochs} | batch={args.batch_size} | learning rate={args.lr:g}")
    if args.max_train_batches or args.max_val_batches:
        print("*** DRY-RUN MODE: limited batches, results are NOT scientific! ***")

    best_mse = float("inf")
    best_epoch = -1
    history = []
    ckpt_path = out / "best_cnn.pt"
    for epoch in range(1, args.epochs + 1):
        train_mse = train_epoch(model, train_loader, optimizer, criterion, device, args.max_train_batches)
        val_mse, val_psnr = validate_epoch(model, val_loader, device, args.max_val_batches)
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse,
                        "val_psnr_db": val_psnr})
        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            torch.save({"state_dict": model.state_dict(), "channels": args.channels,
                        "blocks": args.blocks, "epoch": epoch, "val_mse": val_mse}, ckpt_path)
            marker = "  [best]"
        else:
            marker = ""
        print(f"Epoch {epoch:2d}/{args.epochs} | train MSE={train_mse:.6f} "
              f"| val MSE={val_mse:.6f} | val PSNR={val_psnr:.3f} dB{marker}", flush=True)

    with (out / "storia_training.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, out)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    print(f"\nBest model: epoch {best_epoch} | MSE validation={best_mse:.6f}")
    evaluate_and_save(model, val_loader, device, out, args.max_val_batches)
    print(f"Results saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
