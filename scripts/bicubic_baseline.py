#!/usr/bin/env python3
"""Evaluate Pillow bicubic interpolation as a no-training baseline.

The default split is validation, not test. RGB values are normalized to [0, 1]
after uint8 bicubic resizing. Example::

    python scripts/bicubic_baseline.py --data data/TNG-RealSR --out outputs/bicubic"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def get_pairs(root: Path, split: str):
    """Match low- and high-resolution PNG files by filename."""
    lr_dir, hr_dir = root / split / "LR", root / split / "HR"
    if not lr_dir.is_dir() or not hr_dir.is_dir():
        raise FileNotFoundError(f"Missing LR/HR directories in {root / split}")
    lr_files = {p.name: p for p in lr_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
    hr_files = {p.name: p for p in hr_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
    if not lr_files or lr_files.keys() != hr_files.keys():
        raise ValueError(
            f"Mismatched pairs: only LR={sorted(lr_files.keys()-hr_files.keys())[:5]}, "
            f"only HR={sorted(hr_files.keys()-lr_files.keys())[:5]}"
        )
    return [(name, lr_files[name], hr_files[name]) for name in sorted(lr_files)]


def load_rgb(path: Path):
    """Read an RGB image from disk without altering its pixel values."""
    with Image.open(path) as img:
        if img.mode != "RGB":
            raise ValueError(f"Non-RGB image: {path}, mode={img.mode}")
        return img.copy()


def process_pair(lr_path: Path, hr_path: Path):
    """Upsample an LR image and evaluate bicubic metrics against HR."""
    lr_img, hr_img = load_rgb(lr_path), load_rgb(hr_path)
    if hr_img.size != (2 * lr_img.width, 2 * lr_img.height):
        raise ValueError(f"Dimensioni inattese: {lr_path.name}: LR={lr_img.size}, HR={hr_img.size}")

    # Apply the same resampling procedure to every image and downstream model.
    bic_img = lr_img.resize(hr_img.size, resample=Image.Resampling.BICUBIC)
    bic = np.asarray(bic_img, dtype=np.float32) / 255.0
    hr = np.asarray(hr_img, dtype=np.float32) / 255.0

    # MSE is averaged over all RGB channels and pixels, normalized to [0, 1].
    mse = float(np.mean((bic - hr) ** 2, dtype=np.float64))
    # PSNR = 10 log10(MAX^2 / MSE), with MAX = 1; reported in decibels.
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))
    # RGB SSIM uses data_range=1 and the standard 7 x 7 window.
    ssim = float(structural_similarity(hr, bic, channel_axis=2, data_range=1.0))
    return {"mse": mse, "psnr_db": psnr, "ssim": ssim}, np.asarray(lr_img), np.asarray(bic_img), np.asarray(hr_img)


def plot_distributions(rows, out_dir: Path):
    """Plot distributions of image-level quality measurements."""
    fields = [("mse", "MSE (scala [0, 1])"), ("psnr_db", "PSNR (dB)"), ("ssim", "SSIM")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, (key, label) in zip(axes, fields):
        vals = np.array([r[key] for r in rows], dtype=float)
        ax.hist(vals[np.isfinite(vals)], bins=30, edgecolor="white", linewidth=0.5)
        ax.axvline(float(np.mean(vals)), color="black", linestyle="--", linewidth=1.5, label="Media")
        ax.set_xlabel(label)
        ax.set_ylabel("Numero di images")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Bicubic baseline: per-image metrics")
    fig.tight_layout()
    fig.savefig(out_dir / "distribuzioni_metriche.png", dpi=180)
    plt.close(fig)


def plot_examples(rows, root: Path, split: str, out_dir: Path):
    # Validation examples are selected at low, median, and high bicubic SSIM.
    """Save side-by-side reconstructions for selected example images."""
    ordered = sorted(rows, key=lambda r: r["ssim"])
    picks = [("SSIM più bassa", ordered[0]), ("SSIM median", ordered[len(ordered)//2]),
             ("SSIM più alta", ordered[-1])]
    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for row_idx, (label, record) in enumerate(picks):
        name = record["filename"]
        _, lr, bic, hr = process_pair(root / split / "LR" / name, root / split / "HR" / name)
        for j, (img, title) in enumerate(zip((lr, bic, hr),
                                           ("LR (96 × 96)", "Bicubic (192 × 192)", "HR (192 × 192)"))):
            axes[row_idx, j].imshow(img, interpolation="nearest")
            axes[row_idx, j].axis("off")
            if row_idx == 0:
                axes[row_idx, j].set_title(title)
        axes[row_idx, 0].set_ylabel(label, fontsize=10)
        axes[row_idx, 1].text(0.5, -0.055,
                              f"SSIM={record['ssim']:.3f} | PSNR={record['psnr_db']:.2f} dB",
                              transform=axes[row_idx, 1].transAxes, ha="center", va="top", fontsize=9)
    fig.suptitle("Examples selected by bicubic SSIM on validation images", fontsize=13)
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    fig.savefig(out_dir / "esempi_bicubic.png", dpi=170)
    plt.close(fig)


def main():
    """Parse command-line options and run the complete analysis workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("~/ML/TNG-RealSR-main"))
    parser.add_argument("--out", type=Path, default=Path("risultati_bicubic"))
    parser.add_argument("--split", choices=["val", "train", "test"], default="val",
                        help="Validation by default. Reserve the test split for final evaluation!")
    args = parser.parse_args()
    root, out = args.data.expanduser(), args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pairs = get_pairs(root, args.split)
    print(f"Bicubic evaluation su split={args.split}: {len(pairs)} coppie")

    rows = []
    for i, (name, lr_path, hr_path) in enumerate(pairs, 1):
        metrics, _, _, _ = process_pair(lr_path, hr_path)
        rows.append({"filename": name, **metrics})
        if i % 100 == 0 or i == len(pairs):
            print(f"  elaborate {i}/{len(pairs)} images")

    with (out / "metriche_per_immagine.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "mse", "psnr_db", "ssim"])
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"Baseline bicubica | split: {args.split} | coppie: {len(rows)}",
             "Crops: none; bicubic via Pillow, RGB uint8 -> [0, 1]",
             "MSE pixelwise su tutti i channels; PSNR MAX=1; SSIM RGB channel_axis=2, data_range=1.",
             "Per-image statistics (sample standard deviation ddof=1):", ""]
    for key, label in (("mse", "MSE"), ("psnr_db", "PSNR [dB]"), ("ssim", "SSIM")):
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("Non-finite value found; inspect the images")
        avg = float(vals.mean())
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        lines.append(f"{label:<12}: mean = {avg:.6f} | std = {std:.6f} | median = {np.median(vals):.6f}")
    summary = "\n".join(lines) + "\n"
    print("\n" + summary)
    (out / "riepilogo.txt").write_text(summary, encoding="utf-8")
    plot_distributions(rows, out)
    if args.split == "val":
        plot_examples(rows, root, args.split, out)
    print(f"Risultati in: {out.resolve()}")


if __name__ == "__main__":
    main()
