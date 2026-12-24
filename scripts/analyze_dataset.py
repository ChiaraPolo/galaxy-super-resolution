#!/usr/bin/env python3
"""Explore the TNG-RealSR dataset without training a model.

Check paired low-/high-resolution image files, spatial dimensions, and
summary RGB statistics. Example::

    python scripts/analyze_dataset.py --data data/TNG-RealSR --out outputs/dataset"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening interactive display windows.
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def list_pairs(data_dir: Path, split: str):
    """List and validate paired low-/high-resolution image filenames."""
    hr_dir = data_dir / split / "HR"
    lr_dir = data_dir / split / "LR"
    if not hr_dir.is_dir() or not lr_dir.is_dir():
        raise FileNotFoundError(f"Missing directories in {data_dir / split}: servono HR/ e LR/")

    # Ignore non-PNG metadata files, such as Windows ':Zone.Identifier' streams.
    hr = {p.name: p for p in hr_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
    lr = {p.name: p for p in lr_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
    only_hr = sorted(hr.keys() - lr.keys())
    only_lr = sorted(lr.keys() - hr.keys())
    if only_hr or only_lr:
        raise ValueError(
            f"{split}: file senza corrispondente coppia. "
            f"Only HR: {only_hr[:5]} (tot. {len(only_hr)}); "
            f"only LR: {only_lr[:5]} (tot. {len(only_lr)})"
        )
    names = sorted(hr.keys())
    if not names:
        raise ValueError(f"No paired PNG files found in {data_dir / split}")
    return [(lr[name], hr[name]) for name in names]


def check_images(pairs, split: str):
    """Validate all pairs without loading every image fully into memory."""
    sizes = set()
    for lr_path, hr_path in pairs:
        with Image.open(lr_path) as im_lr, Image.open(hr_path) as im_hr:
            if im_lr.mode != "RGB" or im_hr.mode != "RGB":
                raise ValueError(f"{split}/{lr_path.name}: formato non RGB")
            sizes.add((im_lr.size, im_hr.size))
            if im_hr.width != 2 * im_lr.width or im_hr.height != 2 * im_lr.height:
                raise ValueError(f"{split}/{lr_path.name}: HR/LR size ratio is not 2")
    return sizes


def sample_subset(pairs, max_images: int, seed: int):
    """Reproducible sampling avoids processing every image unnecessarily."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(pairs), size=min(max_images, len(pairs)), replace=False))
    return [pairs[i] for i in idx]


def measure_pixels(pairs, pixels_per_image: int, seed: int):
    """Estimate channel statistics from sampled image pixels."""
    rng = np.random.default_rng(seed)
    lr_pixels, hr_pixels = [], []
    per_image = []
    for lr_path, hr_path in pairs:
        with Image.open(lr_path) as im:
            lr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(hr_path) as im:
            hr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        for arr, collector in ((lr, lr_pixels), (hr, hr_pixels)):
            flat = arr.reshape(-1, 3)
            indices = rng.choice(len(flat), size=min(pixels_per_image, len(flat)), replace=False)
            collector.append(flat[indices])
        per_image.append((lr_path.name, float(lr.mean()), float(hr.mean())))
    return np.concatenate(lr_pixels), np.concatenate(hr_pixels), per_image


def plot_histograms(lr_pixels, hr_pixels, dest: Path):
    """Plot the measured distributions for the selected image split."""
    colors = ("red", "green", "blue")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)
    for ax, values, name in zip(axes, (lr_pixels, hr_pixels), ("LR", "HR")):
        for channel, color in enumerate(colors):
            ax.hist(values[:, channel], bins=np.arange(257) - 0.5,
                    density=True, histtype="step", linewidth=1.2,
                    color=color, label=color.upper())
        ax.set(title=f"RGB value distribution — {name}", xlabel="Pixel value (0–255)",
               xlim=(0, 255))
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("Densità normalizzata")
    fig.savefig(dest, dpi=170)
    plt.close(fig)


def plot_examples(pairs, dest: Path):
    """Save side-by-side reconstructions for selected example images."""
    fig, axes = plt.subplots(len(pairs), 3, figsize=(10, 3.5 * len(pairs)),
                             squeeze=False, constrained_layout=True)
    for row, (lr_path, hr_path) in enumerate(pairs):
        with Image.open(lr_path) as im:
            lr_im = im.convert("RGB")
        with Image.open(hr_path) as im:
            hr_im = im.convert("RGB")
        bicubic_im = lr_im.resize(hr_im.size, resample=Image.Resampling.BICUBIC)
        for ax, picture, heading in zip(axes[row], (lr_im, bicubic_im, hr_im),
                                        ("Original LR", "LR → bicubic", "HR reference")):
            ax.imshow(picture)
            ax.set_title(heading, fontsize=10)
            ax.axis("off")
        axes[row, 0].set_ylabel(lr_path.stem, rotation=90, fontsize=8)
    fig.savefig(dest, dpi=170)
    plt.close(fig)


def main():
    """Parse command-line options and run the complete analysis workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing train/, val/, and test/")
    parser.add_argument("--out", type=Path, default=Path("analisi_dataset"))
    parser.add_argument("--sample-images", type=int, default=120,
                        help="How many TRAIN pairs to sample for histograms (default: 120)")
    parser.add_argument("--pixels-per-image", type=int, default=3000,
                        help="Random pixels per image and resolution (default: 3000)")
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.sample_images < 1 or args.pixels_per_image < 1 or args.examples < 1:
        parser.error("--sample-images, --pixels-per-image and --examples must be positive")

    args.out.mkdir(parents=True, exist_ok=True)
    lines = ["TNG-RealSR — exploratory analysis", ""]
    all_pairs = {}
    for split in ("train", "val", "test"):
        pairs = list_pairs(args.data.expanduser(), split)
        sizes = check_images(pairs, split)
        all_pairs[split] = pairs
        line = f"{split:5}: {len(pairs):4} coppie | dimensions (LR, HR): {sorted(sizes)}"
        print(line)
        lines.append(line)

    subset = sample_subset(all_pairs["train"], args.sample_images, args.seed)
    lr, hr, per_image = measure_pixels(subset, args.pixels_per_image, args.seed)
    lines.extend(("", f"Statistiche su {len(subset)} randomly selected TRAIN pairs",
                  f"Sampled pixels per resolution: {len(lr)}", ""))
    for label, arr in (("LR", lr), ("HR", hr)):
        means = arr.mean(axis=0)
        stds = arr.std(axis=0)
        line = (f"{label} RGB | medie [R,G,B] = {np.round(means, 2)}; "
                f"dev. standard = {np.round(stds, 2)}; "
                f"min = {arr.min(axis=0)}; max = {arr.max(axis=0)}")
        print(line)
        lines.append(line)

    # Use all pixels of each sampled image when comparing image-level means.
    mean_difference = np.array([hr_mean - lr_mean for _, lr_mean, hr_mean in per_image])
    line = (f"Mean across images of the differences (mean HR − mean LR): "
            f"{mean_difference.mean():.2f} ± {mean_difference.std():.2f} livelli RGB")
    print(line)
    lines.append(line)
    lines.extend(("", "Note: PNG RGB intensities are not calibrated physical fluxes.",
                  "These descriptive statistics are not photometric measurements."))

    plot_histograms(lr, hr, args.out / "istogrammi_rgb.png")
    plot_examples(sample_subset(all_pairs["train"], args.examples, args.seed + 1),
                  args.out / "esempi_lr_bicubic_hr.png")
    (args.out / "statistiche.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nFile creati in: {args.out.resolve()}")
    for name in ("statistiche.txt", "istogrammi_rgb.png", "esempi_lr_bicubic_hr.png"):
        print("  -", name)


if __name__ == "__main__":
    main()
