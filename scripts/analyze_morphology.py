#!/usr/bin/env python3
"""Evaluate complementary spatial diagnostics on the validation split.

Metrics: central-crop SSIM (square 96 x 96), RGB radial-profile RMSE
(4-pixel annuli below radius 72 pixels), and central gradient MAE
(disk radius 48 pixels, Gaussian sigma = 1 pixel). Profiles use the
mean of RGB channels, not photometrically calibrated brightness.
Numerical metrics do not clip model outputs; plotting may clip them."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader

from cnn_model import GalaxySRCNN
from galaxy_dataset import GalaxySRDataset


def choose_device(name: str) -> torch.device:
    """Select the requested CPU or CUDA device, validating CUDA availability."""
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available: use --device cpu")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def to_hwc(x: torch.Tensor) -> np.ndarray:
    """Convert a CHW PyTorch tensor to a CPU NumPy HWC array."""
    return x.detach().cpu().permute(1, 2, 0).numpy()


def masks(h: int, w: int, radius: float, halfwidth: int, max_r: float, dr: float):
    """Build central-square, central-disk, and radial-annulus geometric masks."""
    yy, xx = np.indices((h, w))
    rr = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2)
    # Centered square crop of side 2 * halfwidth for even-sized images.
    y0, y1 = h // 2 - halfwidth, h // 2 + halfwidth
    x0, x1 = w // 2 - halfwidth, w // 2 + halfwidth
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        raise ValueError("Central crop lies outside the image")
    roi = (slice(y0, y1), slice(x0, x1))
    circle = rr <= radius
    edges = np.arange(0, max_r + dr * .5, dr, dtype=np.float64)
    if edges[-1] < max_r:
        edges = np.r_[edges, max_r]
    rings = [(rr >= a) & (rr < b) for a, b in zip(edges[:-1], edges[1:])]
    if len(rings) == 0 or any(not ring.any() for ring in rings):
        raise ValueError("Empty radial annuli: check max_r and dr")
    centers = (edges[:-1] + edges[1:]) / 2
    return roi, circle, rings, centers


def central_ssim(pred: np.ndarray, hr: np.ndarray, roi) -> float:
    """Compute RGB SSIM using only the central square crop."""
    return float(structural_similarity(hr[roi], pred[roi], channel_axis=2, data_range=1.0))


def profile(image: np.ndarray, rings) -> np.ndarray:
    """Return one mean RGB intensity per annulus, without Gaussian smoothing.

    The pixelwise arithmetic mean of R, G and B is used as an intensity
    proxy; it is not photometrically calibrated surface brightness.
    """
    intensity = np.mean(image.astype(np.float64), axis=2)
    return np.array([intensity[m].mean() for m in rings])


def gradient_xy(image: np.ndarray, sigma: float):
    """Smooth the image with a Gaussian and compute horizontal/vertical derivatives."""
    im = gaussian_filter(image.astype(np.float64), sigma=(sigma, sigma, 0), mode="reflect")
    # HWC: compute horizontal Dx and vertical Dy separately for each channel.
    dy, dx = np.gradient(im, axis=(0, 1))
    return dx, dy


def grad_mae(dx: np.ndarray, dy: np.ndarray, hx: np.ndarray, hy: np.ndarray,
             mask: np.ndarray) -> float:
    """Average |Dx(pred) - Dx(HR)| and |Dy(pred) - Dy(HR)| in the mask.

    The two directional component errors are averaged equally, with all
    three RGB channels included. Input gradients must use identical sigma.
    """
    return float((np.abs(dx[mask] - hx[mask]).mean() +
                  np.abs(dy[mask] - hy[mask]).mean()) / 2)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n=2000):
    """Bootstrap an image-level mean to estimate a confidence interval."""
    if len(values) < 2:
        return float(values[0]), float(values[0])
    means = np.array([values[rng.integers(0, len(values), len(values))].mean()
                      for _ in range(n)])
    return tuple(float(v) for v in np.quantile(means, [.025, .975]))


def save_summary(rows, out: Path, params):
    """Write numerical summaries of the spatial diagnostics to disk."""
    rng = np.random.default_rng(2026)
    lines = [
        f"Validation set: {len(rows)} images",
        "Metrics use unclipped RGB /255; the test split is not accessed.",
        f"SSIM on a central square crop of side {2*params.halfwidth} pixel, not a circular mask.",
        f"RGB Dx,Dy gradients in the disk r={params.radius:g} pixel; Gaussian smoothing sigma={params.sigma:g} px.",
        f"Mean RGB radial intensity profiles: annuli of width {params.dr:g} pixel up to r={params.max_radius:g} pixel.",
        "95% paired bootstrap intervals over images at fixed model weights; training-seed variability is not included.",
        "These diagnostics are not calibrated photometric or morphological measurements.",
    ]
    groups = [
        ("Central SSIM (higher is better)", "ssim_centro_bic", "ssim_centro_cnn", "delta_ssim_centro", "+"),
        ("RGB gradient error (lower is better)", "grad_mae_bic", "grad_mae_cnn", "gain_grad_mae", "+"),
        ("RGB radial-profile RMSE (lower is better)", "profilo_rmse_bic", "profilo_rmse_cnn", "gain_profilo_rmse", "+"),
    ]
    for label, a, b, d, _ in groups:
        vals_a = np.array([r[a] for r in rows])
        vals_b = np.array([r[b] for r in rows])
        vals_d = np.array([r[d] for r in rows])
        lo, hi = bootstrap_mean(vals_d, rng)
        lines.extend([
            f"\n{label}",
            f"  Bicubic: mean={vals_a.mean():.6f}, median={np.median(vals_a):.6f}",
            f"  CNN:      mean={vals_b.mean():.6f}, median={np.median(vals_b):.6f}",
            f"  Mean per-image improvement={vals_d.mean():+.6f} (95% CI [{lo:+.6f}, {hi:+.6f}])",
            f"  Images improved: {(vals_d > 0).sum()}/{len(rows)} ({100*np.mean(vals_d > 0):.1f}%)",
        ])
    message = "\n".join(lines) + "\n"
    (out / "riepilogo_morfologia.txt").write_text(message, encoding="utf-8")
    print("\n" + message)


def plot_histograms(rows, out: Path):
    """Plot the measured distributions for the selected image split."""
    specs = [
        ("delta_ssim_centro", "ΔCentral-crop SSIM"),
        ("gain_grad_mae", "Gradient error: bicubic − CNN"),
        ("gain_profilo_rmse", "Radial-profile RMSE: bicubic − CNN"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, title) in zip(axes, specs):
        vals = np.array([r[key] for r in rows])
        ax.hist(vals, bins=30)
        ax.axvline(0, linestyle="--", color="black", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Improvement (+ = CNN best)")
        ax.set_ylabel("Number of galaxies")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "distribuzioni_morfologia.png", dpi=150)
    plt.close(fig)


def show_examples(model, data, device, rows, out: Path, args):
    # Select examples using percentiles of the central SSIM improvement;
    # do not select only the most favorable reconstruction cases.
    """Create side-by-side visual comparisons for representative samples."""
    order = np.argsort([r["delta_ssim_centro"] for r in rows])
    picks = [int(order[round((len(order)-1)*q)]) for q in (.10,.50,.90)]
    fig_p, axes_p = plt.subplots(3, 1, figsize=(8.5, 10), squeeze=False)
    fig_g, axes_g = plt.subplots(3, 5, figsize=(16, 9), squeeze=False)
    for i, index in enumerate(picks):
        datum = data[index]
        with torch.no_grad():
            bic = to_hwc(datum["bicubic"])
            hr = to_hwc(datum["hr"])
            cn = to_hwc(model(datum["bicubic"].unsqueeze(0).to(device))[0])
        h, w, _ = hr.shape
        _, _, rings, rcenter = masks(h, w, args.radius, args.halfwidth, args.max_radius, args.dr)
        ax = axes_p[i, 0]
        for im, lab in ((hr, "HR target"), (bic, "Bicubic"), (cn, "CNN")):
            ax.plot(rcenter, profile(im, rings), label=lab)
        ax.set_ylabel("Mean RGB intensity / 255")
        ax.set_xlabel("Radius from the image center (pixel)")
        ax.set_title(f"{datum['filename']} | percentile ΔSSIM ~ {int((.1,.5,.9)[i]*100)}")
        ax.legend()
        ax.grid(alpha=.2)
        # Visualize mean absolute RGB gradient errors from Dx and Dy components.
        hx, hy = gradient_xy(hr, args.sigma)
        gx_b, gy_b = gradient_xy(bic, args.sigma)
        gx_c, gy_c = gradient_xy(cn, args.sigma)
        err_b = (np.abs(gx_b - hx) + np.abs(gy_b - hy)).mean(axis=2) / 2
        err_c = (np.abs(gx_c - hx) + np.abs(gy_c - hy)).mean(axis=2) / 2
        vmax = max(float(np.quantile(err_b, .99)), float(np.quantile(err_c, .99)), 1e-8)
        for j, (im, title) in enumerate(((bic, "Bicubic"), (cn, "CNN"), (hr, "HR target"))):
            axes_g[i, j].imshow(np.clip(im, 0, 1), interpolation="nearest")
            axes_g[i, j].set_title(title if i == 0 else "")
            axes_g[i, j].axis("off")
        for j, (im, title) in enumerate(((err_b, "Bicubic gradient error"), (err_c, "Gradient error CNN")), start=3):
            axes_g[i, j].imshow(im, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
            axes_g[i, j].set_title(title if i == 0 else "")
            axes_g[i, j].axis("off")
        axes_g[i, 0].text(0, -5, datum["filename"], fontsize=8)
    fig_p.suptitle("Radial profiles of mean RGB intensity (not calibrated photometry)")
    fig_p.tight_layout()
    fig_p.savefig(out / "profili_radiali.png", dpi=150)
    plt.close(fig_p)
    fig_g.suptitle("Gradient error maps: same color scale within each row")
    fig_g.tight_layout()
    fig_g.savefig(out / "mappe_gradienti.png", dpi=145)
    plt.close(fig_g)
    print("Selected examples (percentiles 10/50/90 of central ΔSSIM):", ", ".join(rows[k]["filename"] for k in picks))


@torch.no_grad()
def main():
    """Compute and save validation-only central SSIM, gradients, and profiles."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("analisi_morfologica"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--halfwidth", type=int, default=48, help="SSIM crop width = 2*halfwidth")
    parser.add_argument("--radius", type=float, default=48, help="Disk radius for gradients")
    parser.add_argument("--max-radius", type=float, default=72, help="Maximum radial-profile radius")
    parser.add_argument("--dr", type=float, default=4, help="Radial annulus width (pixel)")
    parser.add_argument("--sigma", type=float, default=1, help="Sigma Gaussian smoothing (pixel)")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.halfwidth < 4 or args.radius <= 0
        or args.max_radius <= 0 or args.dr <= 0 or args.sigma < 0):
        parser.error("Invalid parameters")
    device = choose_device(args.device)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    for key in ("state_dict", "channels", "blocks"):
        if key not in checkpoint:
            raise KeyError(f"Checkpoint missing {key!r}")
    model = GalaxySRCNN(channels=int(checkpoint["channels"]), num_blocks=int(checkpoint["blocks"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    data = GalaxySRDataset(args.data.expanduser(), "val")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    rows = []
    config = None
    for batch in loader:
        b = batch["bicubic"].to(device)
        pred = model(b).cpu()
        for i, fname in enumerate(batch["filename"]):
            bic = to_hwc(batch["bicubic"][i])
            cnn = to_hwc(pred[i])
            hr = to_hwc(batch["hr"][i])
            h, w, _ = hr.shape
            if config is None:
                config = masks(h, w, args.radius, args.halfwidth, args.max_radius, args.dr)
            roi, circle, rings, _ = config
            sb, sc = central_ssim(bic, hr, roi), central_ssim(cnn, hr, roi)
            ph = profile(hr, rings)
            pb, pc = profile(bic, rings), profile(cnn, rings)
            rb = float(np.sqrt(np.mean((pb-ph)**2)))
            rc = float(np.sqrt(np.mean((pc-ph)**2)))
            dxh, dyh = gradient_xy(hr, args.sigma)
            dxb, dyb = gradient_xy(bic, args.sigma)
            dxc, dyc = gradient_xy(cnn, args.sigma)
            gb = grad_mae(dxb, dyb, dxh, dyh, circle)
            gc = grad_mae(dxc, dyc, dxh, dyh, circle)
            rows.append(dict(filename=fname, ssim_centro_bic=sb, ssim_centro_cnn=sc,
                             delta_ssim_centro=sc-sb,
                             grad_mae_bic=gb, grad_mae_cnn=gc, gain_grad_mae=gb-gc,
                             profilo_rmse_bic=rb, profilo_rmse_cnn=rc, gain_profilo_rmse=rb-rc))
    if not rows:
        raise ValueError("Empty validation set")
    with (out / "metriche_morfologia_per_immagine.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_summary(rows, out, args)
    plot_histograms(rows, out)
    show_examples(model, data, device, rows, out, args)
    print(f"Saved to: {out.resolve()}\n"
          "- riepilogo_morfologia.txt\n- metriche_morfologia_per_immagine.csv\n"
          "- distribuzioni_morfologia.png\n- profili_radiali.png\n- mappe_gradienti.png")


if __name__ == "__main__":
    main()
