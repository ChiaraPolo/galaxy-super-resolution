#!/usr/bin/env python3
"""Compare exploratory CNN and GAN reconstructions on validation images.

Historical optional analysis, not a component of the primary results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

GLOBAL = [
    ('PSNR globale (dB)', 'cnn_psnr_db', 'gan_psnr_db', +1),
    ('SSIM globale', 'cnn_ssim', 'gan_ssim', +1),
    ('MSE globale', 'cnn_mse', 'gan_mse', -1),
]
MORPH = [
    ('Central SSIM', 'ssim_centro_cnn', +1),
    ('Errore gradienti centrali', 'grad_mae_cnn', -1),
    ('RMSE profilo radiale', 'profilo_rmse_cnn', -1),
]


def load_csv(path: Path, keys: set[str]):
    """Load per-image quality metrics from a saved CSV file."""
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        cols = set(reader.fieldnames or [])
        missing = (keys | {'filename'}) - cols
        if missing:
            raise ValueError(f'{path}: mancano le colonne {sorted(missing)}')
        rows = {}
        for row in reader:
            name = row['filename']
            if name in rows:
                raise ValueError(f'{path}: duplicato {name}')
            rows[name] = {k: float(row[k]) for k in keys}
    if not rows:
        raise ValueError(f'{path}: file vuoto')
    return rows


def bootstrap_delta(values: np.ndarray, rng: np.random.Generator, iterations=10000):
    """Estimate percentile confidence bounds by paired image resampling."""
    n = len(values)
    means = np.empty(iterations)
    for i in range(0, iterations, 400):
        j = min(i + 400, iterations)
        ids = rng.integers(0, n, size=(j - i, n))
        means[i:j] = values[ids].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main():
    """Parse command-line options and run the complete analysis workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--global-csv', type=Path, required=True, help='metriche_val_per_immagine.csv da train_gan.py')
    parser.add_argument('--cnn-morph', type=Path, required=True, help='CSV analisi_morfologica della CNN a 32 channels')
    parser.add_argument('--gan-morph', type=Path, required=True, help='CSV analisi_morfologica della GAN')
    parser.add_argument('--out', type=Path, default=Path('confronto_cnn_gan'))
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error('bootstrap deve essere almeno 100')
    global_keys = {col for _, a, b, _ in GLOBAL for col in (a, b)}
    morph_keys = {col for _, col, _ in MORPH}
    g = load_csv(args.global_csv, global_keys)
    c = load_csv(args.cnn_morph, morph_keys)
    a = load_csv(args.gan_morph, morph_keys)
    if not (set(g) == set(c) == set(a)):
        raise ValueError(f'Gli insiemi delle images non coincidono: global={len(g)}, cnn={len(c)}, gan={len(a)}')
    names = sorted(g)
    rng = np.random.default_rng(2026)
    records = {name: {'filename': name} for name in names}
    results = []
    plot_data = []
    for label, x, y, sign in GLOBAL:
        old = np.array([g[name][x] for name in names]); new = np.array([g[name][y] for name in names])
        delta = sign * (new - old)
        results.append((label, old, new, delta))
        plot_data.append((label, delta))
        key = x.removeprefix('cnn_')
        for name, v in zip(names, delta): records[name][f'vantaggio_gan_{key}'] = float(v)
    for label, key, sign in MORPH:
        old = np.array([c[name][key] for name in names]); new = np.array([a[name][key] for name in names])
        delta = sign * (new - old)
        results.append((label, old, new, delta))
        plot_data.append((label, delta))
        for name, v in zip(names, delta): records[name][f'vantaggio_gan_{key}'] = float(v)
    args.out.mkdir(parents=True, exist_ok=True)
    lines = [
        f'Confronto CNN vs GAN su {len(names)} images appaiate di validation.',
        'Differenza positiva = vantaggio della GAN; per gli errori si usa CNN - GAN.',
        'IC 95% bootstrap sulle images con pesi fissati (does not include seed o scelta su validation).',
        'Six exploratory comparisons; no multiple-testing correction.',
    ]
    for label, old, new, delta in results:
        lo, hi = bootstrap_delta(delta, rng, args.bootstrap)
        positive, negative, tied = (int((delta > 1e-12).sum()), int((delta < -1e-12).sum()), int((abs(delta) <= 1e-12).sum()))
        pct = 100 * (new.mean() / old.mean() - 1) if old.mean() != 0 else float('nan')
        lines.extend([
            '', label,
            f'  CNN mean: {old.mean():.9f} | GAN mean: {new.mean():.9f}',
            f'  Vantaggio GAN medio: {delta.mean():+.9f} | median: {np.median(delta):+.9f}',
            f'  IC bootstrap 95%: [{lo:+.9f}, {hi:+.9f}]',
            f'  GAN best/peggiore/pari: {positive}/{negative}/{tied}',
            f'  Relative change (GAN-CNN)/CNN: {pct:+.3f}%',
        ])
    report = '\n'.join(lines) + '\n'
    print(report)
    (args.out/'riepilogo_confronto.txt').write_text(report, encoding='utf-8')
    with (args.out/'differenze_appaiate.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[names[0]]))
        writer.writeheader(); writer.writerows(records[name] for name in names)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (label, delta) in zip(axs.ravel(), plot_data):
        ax.hist(delta, bins=28, color='#4c78a8', alpha=.8)
        ax.axvline(0, color='#222222', linewidth=1.2, linestyle='--')
        ax.axvline(delta.mean(), color='#d17a22', linewidth=1.5)
        ax.set_title(label)
        ax.set_xlabel('Vantaggio GAN (+ = best)')
        ax.set_ylabel('Numero images')
        ax.grid(alpha=.15)
    fig.suptitle('CNN vs GAN: differenze appaiate sulle stesse images di validation')
    fig.tight_layout()
    fig.savefig(args.out/'differenze_appaiate.png', dpi=145)
    plt.close(fig)
    print('File salvati in:', args.out.resolve())


if __name__ == '__main__':
    main()
