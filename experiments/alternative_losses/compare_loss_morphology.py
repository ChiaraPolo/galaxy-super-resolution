#!/usr/bin/env python3
"""Compare morphology-related validation metrics for exploratory losses.

Historical analysis; not part of the primary MSE-only CNN results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METRICS = [
    ('Central SSIM', 'ssim_centro_cnn', +1, 'ΔCentral SSIM'),
    ('Central gradient error', 'grad_mae_cnn', -1, 'MSE − gradloss (gradient error)'),
    ('Radial-profile RMSE', 'profilo_rmse_cnn', -1, 'MSE − gradloss (profile error)'),
]
BIC_KEYS = ('ssim_centro_bic', 'grad_mae_bic', 'profilo_rmse_bic')


def load_csv(path: Path):
    """Load per-image quality metrics from a saved CSV file."""
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'filename', *(m[1] for m in METRICS), *BIC_KEYS}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns: {sorted(missing)}')
        data = {}
        for row in reader:
            name = row['filename']
            if name in data:
                raise ValueError(f'{path}: duplicate filename: {name}')
            data[name] = {col: float(row[col]) for col in required if col != 'filename'}
    if not data:
        raise ValueError(f'{path}: empty CSV')
    return data


def paired_bootstrap_mean(d: np.ndarray, rng: np.random.Generator, n: int):
    # Memory usage remains bounded even for 10,000 bootstrap draws and 358 images.
    """Bootstrap paired changes in per-image metrics."""
    nimg = len(d)
    means = np.empty(n, dtype=np.float64)
    chunk = 500
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        idx = rng.integers(0, nimg, size=(stop-start, nimg))
        means[start:stop] = d[idx].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main():
    """Parse experiment options and execute the recorded analysis workflow."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mse', type=Path, required=True, help='Morphology metrics CSV from the MSE-only CNN')
    parser.add_argument('--grad', type=Path, required=True, help='Morphology metrics CSV from the gradient-loss CNN')
    parser.add_argument('--out', type=Path, default=Path('confronto_loss_morfologia'))
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--seed-bootstrap', type=int, default=2026)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error('--bootstrap must be at least 100')
    mse = load_csv(args.mse)
    grad = load_csv(args.grad)
    if set(mse) != set(grad):
        only_mse = sorted(set(mse)-set(grad))
        only_grad = sorted(set(grad)-set(mse))
        raise ValueError(f'Different image sets! MSE only: {only_mse[:5]}; gradient loss only: {only_grad[:5]}')
    names = sorted(mse)
    for name in names:
        for key in BIC_KEYS:
            if not np.isclose(mse[name][key], grad[name][key], rtol=1e-7, atol=1e-9):
                raise ValueError(f'Inconsistent bicubic baseline: {name}, {key}')

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed_bootstrap)
    lines = [f'Paired comparison on {len(names)} validation images',
             'Positive values favor the CNN trained with the gradient loss.',
             '95% paired bootstrap CI over images with fixed model weights.',
             'The CI excludes training-seed variability and does not correct for validation model selection.']
    arrays = []
    output = []
    for label, col, direction, plotlabel in METRICS:
        a = np.array([mse[name][col] for name in names])
        b = np.array([grad[name][col] for name in names])
        d = direction*(b-a)
        lo, hi = paired_bootstrap_mean(d, rng, args.bootstrap)
        won, lost, tied = int((d>1e-12).sum()), int((d< -1e-12).sum()), int((abs(d)<=1e-12).sum())
        rel = (b.mean()-a.mean())/a.mean()*100 if a.mean()!=0 else float('nan')
        lines.extend(['', label,
                      f'  CNN MSE:      mean={a.mean():.9f}',
                      f'  CNN GradLoss: mean={b.mean():.9f}',
                      f'  Gradient-loss improvement: mean={d.mean():+.9f}; median={np.median(d):+.9f}',
                      f'  95% bootstrap CI for mean difference: [{lo:+.9f}, {hi:+.9f}]',
                      f'  Gradient loss better / worse / tied: {won} / {lost} / {tied}',
                      f'  Relative change (GradLoss − MSE)/MSE: {rel:+.4f}%'])
        arrays.append((d, plotlabel))
    report = '\n'.join(lines)+'\n'
    print('\n'+report)
    (args.out/'confronto_appaiato.txt').write_text(report, encoding='utf-8')

    cols = ['filename']
    for label, col, _, _ in METRICS:
        cols += [f'mse_{col}', f'grad_{col}', f'vantaggio_grad_{col}']
    with (args.out/'differenze_per_immagine.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for name in names:
            row = {'filename': name}
            for _, col, direction, _ in METRICS:
                row[f'mse_{col}'] = mse[name][col]
                row[f'grad_{col}'] = grad[name][col]
                row[f'vantaggio_grad_{col}'] = direction*(grad[name][col]-mse[name][col])
            writer.writerow(row)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for axes, (d, xlabel) in zip(ax, arrays):
        axes.hist(d, bins=28, histtype='stepfilled', alpha=0.72)
        axes.axvline(0, linestyle='--', linewidth=1.5)
        axes.axvline(d.mean(), linestyle=':', linewidth=1.5)
        axes.set_xlabel(xlabel)
        axes.set_ylabel('Number of galaxies')
        axes.grid(alpha=.22)
    fig.suptitle('Paired loss comparison: positive values favor MSE + GradientL1')
    fig.tight_layout()
    fig.savefig(args.out/'distribuzioni_differenze_loss.png', dpi=160)
    plt.close(fig)
    print(f'Files saved to {args.out.resolve()}: confronto_appaiato.txt, differenze_per_immagine.csv, distribuzioni_differenze_loss.png')

if __name__=='__main__':
    main()
