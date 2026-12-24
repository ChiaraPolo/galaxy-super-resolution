#!/usr/bin/env python3
"""Evaluate regional PSNR improvements on the validation split.

Compare a fixed central disk (r <= 48 pixels) and peripheral region
(r >= 72 pixels) using geometric, not galaxy-segmentation, masks.
Only the validation split is accessed. Example::

    python scripts/analyze_regions.py --data data/TNG-RealSR \
        --checkpoint outputs/cnn32/best_cnn.pt --out outputs/regions"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from galaxy_dataset import GalaxySRDataset
from cnn_model import GalaxySRCNN


def choose_device(value: str) -> torch.device:
    """Select the requested CPU or CUDA device, validating CUDA availability."""
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; use --device cpu")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_regions(height: int, width: int, center_radius: float, outer_radius: float):
    """Construct geometric central and peripheral region masks."""
    yy, xx = np.ogrid[:height, :width]
    radius = np.sqrt((xx - (width - 1) / 2.0) ** 2 + (yy - (height - 1) / 2.0) ** 2)
    center = radius <= center_radius
    periphery = radius >= outer_radius
    if not center.any() or not periphery.any():
        raise ValueError("Empty masks: check --r-center e --r-periphery")
    return center, periphery


def mse_masked(image: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    # Unclipped CHW RGB; average over selected pixels and channels.
    """Compute channel-averaged RGB MSE within a Boolean spatial mask."""
    return float(np.mean((image[:, mask].astype(np.float64) -
                          reference[:, mask].astype(np.float64)) ** 2))


def psnr(mse: float) -> float:
    """Convert a mean squared error to peak signal-to-noise ratio in decibels."""
    return float(-10.0 * np.log10(mse)) if mse > 0 else float("inf")


def summarize(rows: list[dict], outfile: Path, center_pixels: int, periphery_pixels: int):
    """Summarize paired central/peripheral improvements over validation images."""
    lines = [
        f"Spatial validation analysis: {len(rows)} coppie",
        "MSE/PSNR are computed on unclipped RGB values divided by 255.",
        "The regions are geometric masks, not a galaxy segmentation.",
        f"Pixel spaziali: centro={center_pixels}, periferia={periphery_pixels}.",
        "Bootstrap intervals: 95% confidence, paired resampling by image; descriptive only.",
    ]
    rng = np.random.default_rng(42)
    for region, label in (("center", "REGIONE CENTRALE"), ("periphery", "REGIONE PERIFERICA")):
        bc = np.array([r[f"{region}_bic_mse"] for r in rows])
        cn = np.array([r[f"{region}_cnn_mse"] for r in rows])
        delta = np.array([r[f"{region}_delta_psnr_db"] for r in rows])
        means = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(2000)])
        lo, hi = np.quantile(means, [0.025, 0.975])
        lines.extend([
            f"\n{label}",
            f"  MSE bicubica mean = {bc.mean():.6f}",
            f"  MSE CNN mean      = {cn.mean():.6f}",
            f"  Per-image PSNR improvement (CNN - bicubic), mean = {delta.mean():+.4f} dB",
            f"  Bootstrap interval for mean ΔPSNR = [{lo:+.4f}, {hi:+.4f}] dB",
            f"  Images with Δ PSNR positivo: {(delta>0).sum()}/{len(delta)} ({100*(delta>0).mean():.1f}%)",
        ])
    message = "\n".join(lines) + "\n"
    outfile.write_text(message, encoding="utf-8")
    print("\n" + message)


def plot_distributions(rows: list[dict], out: Path):
    """Plot distributions of image-level quality measurements."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for region, label in (("center", "Zona centrale"), ("periphery", "Zona periferica")):
        values = np.array([r[f"{region}_delta_psnr_db"] for r in rows])
        ax.hist(values, bins=30, histtype="step", linewidth=1.8, label=f"{label}, mean={values.mean():+.3f} dB")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Δ PSNR = PSNR(CNN) − PSNR(bicubica) [dB]")
    ax.set_ylabel("Numero di images")
    ax.set_title("Per-image PSNR improvement in geometric regions")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "delta_psnr_regioni.png", dpi=160)
    plt.close(fig)


def plot_examples(examples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
                  center_r: float, outer_r: float, out: Path):
    """Save side-by-side reconstructions for selected example images."""
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 5, figsize=(15, 3.1 * len(examples)), squeeze=False)
    for i, (filename, bic, cnn, hr) in enumerate(examples):
        # Convert CHW tensors to HWC arrays for Matplotlib.
        b, c, h = (np.moveaxis(im, 0, -1) for im in (bic, cnn, hr))
        errors = [np.mean(np.abs(b - h), axis=2), np.mean(np.abs(c - h), axis=2)]
        vmax = max(np.quantile(errors[0], .99), np.quantile(errors[1], .99), 1e-8)
        for j, (img, title) in enumerate(zip((b,c,h), ("Bicubic", "CNN", "HR target"))):
            axes[i, j].imshow(np.clip(img, 0, 1), interpolation="nearest")
            axes[i, j].set_title(title if i == 0 else "")
            axes[i, j].axis("off")
        for j in (0, 2):
            axes[i, j].add_patch(plt.Circle(((h.shape[1]-1)/2, (h.shape[0]-1)/2),
                                              center_r, fill=False, edgecolor="cyan", lw=1.2))
            axes[i, j].add_patch(plt.Circle(((h.shape[1]-1)/2, (h.shape[0]-1)/2),
                                              outer_r, fill=False, edgecolor="yellow", lw=1))
        for j, err in enumerate(errors, start=3):
            axes[i, j].imshow(err, cmap="magma", vmin=0, vmax=vmax)
            axes[i, j].set_title(("|Bic−HR| medio RGB" if j == 3 else "|CNN−HR| medio RGB") if i == 0 else "")
            axes[i, j].axis("off")
        axes[i, 0].text(0, -7, filename, fontsize=8)
    fig.suptitle("Geometric masks: cyan circle = center; outside yellow circle = periphery")
    fig.tight_layout()
    fig.savefig(out / "confronti_regioni.png", dpi=140)
    plt.close(fig)


@torch.no_grad()
def main():
    """Parse command-line options and run the complete analysis workflow."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("analisi_regioni"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--r-center", type=float, default=48)
    parser.add_argument("--r-periphery", type=float, default=72)
    args = parser.parse_args()
    if args.batch_size < 1 or args.r_center <= 0 or args.r_periphery <= args.r_center:
        parser.error("Richiesti batch-size >=1 e 0 < r-center < r-periphery")
    device = choose_device(args.device)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    for required in ("state_dict", "channels", "blocks"):
        if required not in ckpt:
            raise KeyError(f"Checkpoint is missing field {required!r}")
    model = GalaxySRCNN(channels=int(ckpt["channels"]), num_blocks=int(ckpt["blocks"]))
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    data = GalaxySRDataset(args.data.expanduser(), "val")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    rows = []
    candidates = []
    shapes = None
    for batch in loader:
        bic = batch["bicubic"].to(device)
        pred = model(bic).cpu().numpy()
        bic_np = batch["bicubic"].numpy()
        hr_np = batch["hr"].numpy()
        _, _, H, W = hr_np.shape
        if shapes is None:
            shapes = make_regions(H, W, args.r_center, args.r_periphery)
        center, periphery = shapes
        for j, fname in enumerate(batch["filename"]):
            item = {"filename": fname}
            for key, mask in (("center", center), ("periphery", periphery)):
                m_bic = mse_masked(bic_np[j], hr_np[j], mask)
                m_cnn = mse_masked(pred[j], hr_np[j], mask)
                item.update({f"{key}_bic_mse": m_bic, f"{key}_cnn_mse": m_cnn,
                             f"{key}_bic_psnr_db": psnr(m_bic), f"{key}_cnn_psnr_db": psnr(m_cnn),
                             f"{key}_delta_psnr_db": psnr(m_cnn) - psnr(m_bic)})
            rows.append(item)
            candidates.append((fname, bic_np[j].copy(), pred[j].copy(), hr_np[j].copy()))
    with (out / "metriche_regioni_per_immagine.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, out / "riepilogo_regioni.txt", int(center.sum()), int(periphery.sum()))
    plot_distributions(rows, out)
    indices = np.argsort([r["center_delta_psnr_db"] for r in rows])
    selection = sorted({int(indices[0]), int(indices[len(indices)//2]), int(indices[-1])})
    plot_examples([candidates[k] for k in selection], args.r_center, args.r_periphery, out)
    print(f"Creati in {out.resolve()}: riepilogo_regioni.txt, metriche_regioni_per_immagine.csv, "
          "delta_psnr_regioni.png, confronti_regioni.png")


if __name__ == "__main__":
    main()
