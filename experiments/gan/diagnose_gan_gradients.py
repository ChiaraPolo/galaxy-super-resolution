#!/usr/bin/env python3
"""Inspect relative gradient magnitudes in exploratory GAN fine-tuning.

Historical diagnostic; no GAN result is required for CNN evaluation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

# Allow direct execution from the repository root without installing a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import numpy as np
import torch
from torch import nn

from cnn_model import GalaxySRCNN
from galaxy_dataset import GalaxySRDataset
from gan_model import ConditionalPatchDiscriminator


def grad_geometry(grad_a, grad_b):
    """Measure the relative norms and alignment of two parameter-gradient sets."""
    with torch.no_grad():
        n2a = sum(float(torch.sum(t.detach().double() ** 2)) for t in grad_a)
        n2b = sum(float(torch.sum(t.detach().double() ** 2)) for t in grad_b)
        dot = sum(float(torch.sum(a.detach().double() * b.detach().double()))
                  for a, b in zip(grad_a, grad_b))
    na, nb = np.sqrt(n2a), np.sqrt(n2b)
    ratio = nb / na if na > 0 else float('nan')
    cos = dot / (na * nb) if na > 0 and nb > 0 else float('nan')
    return na, nb, ratio, cos


def main():
    """Parse experiment options and execute the recorded analysis workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--pretrained', type=Path, required=True)
    p.add_argument('--gan-last', type=Path, required=True,
                   help='gan_last.pt checkpoint containing discriminator state')
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--seed', type=int, default=250)
    p.add_argument('--weight', type=float, default=0.001,
                   help='Adversarial-loss weight previously tested')
    p.add_argument('--out', type=Path, default=Path('diagnostica_pesi_gan'))
    args = p.parse_args()
    if args.samples < 1 or args.weight <= 0:
        p.error('samples and weight must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA is not available')
    device = torch.device('cuda' if args.device == 'cuda' or
                          (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    cnn = torch.load(args.pretrained.expanduser(), map_location='cpu', weights_only=True)
    gan = torch.load(args.gan_last.expanduser(), map_location='cpu', weights_only=True)
    channels = int(cnn['channels'])
    blocks = int(cnn['blocks'])
    disc_channels = int(gan['config']['disc_channels'])
    if int(gan['config']['channels']) != channels or int(gan['config']['blocks']) != blocks:
        raise ValueError('Incompatible CNN and GAN generator architectures')
    G = GalaxySRCNN(channels=channels, num_blocks=blocks).to(device)
    G.load_state_dict(cnn['state_dict'])
    G.eval()
    D = ConditionalPatchDiscriminator(base_channels=disc_channels).to(device)
    D.load_state_dict(gan['discriminator_state_dict'])
    D.eval()
    D.requires_grad_(False)
    params = tuple(G.parameters())
    bce = nn.BCEWithLogitsLoss()

    ds = GalaxySRDataset(args.data, 'train')
    count = min(args.samples, len(ds))
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(ds), size=count, replace=False)
    rows = []
    print(f'Diagnostic on {count} training images; weights unchanged; test split not accessed.')
    print(f'G: {channels} channels, {blocks} blocks; D: {disc_channels} base channels, epoch {gan.get("epoch", "?")}')
    for i, index in enumerate(indices, start=1):
        sample = ds[int(index)]
        bic = sample['bicubic'].unsqueeze(0).to(device)
        hr = sample['hr'].unsqueeze(0).to(device)
        sr = G(bic)
        mse = torch.nn.functional.mse_loss(sr, hr)
        logits = D(bic, sr)
        adv = bce(logits, torch.ones_like(logits))
        gmse = torch.autograd.grad(mse, params, retain_graph=True)
        gadv = torch.autograd.grad(adv, params)
        nm, na, ratio, cosine = grad_geometry(gmse, gadv)
        row = dict(filename=sample['filename'], mse=float(mse.detach()),
                   adv=float(adv.detach()), grad_mse_norm=nm, grad_adv_norm=na,
                   adv_over_mse_grad_norm=ratio, cosine=cosine,
                   weighted_grad_ratio=args.weight * ratio)
        rows.append(row)
        print(f'{i:2d}/{count} {sample["filename"]}: '
              f'|g_adv|/|g_MSE|={ratio:.3g} ; '
              f'lambda*ratio={args.weight*ratio:.3g} ; cos={cosine:+.3f}')

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'rapporti_per_immagine.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    ratios = np.array([r['adv_over_mse_grad_norm'] for r in rows])
    cosine = np.array([r['cosine'] for r in rows])
    finite = ratios[np.isfinite(ratios) & (ratios > 0)]
    if not finite.size:
        raise RuntimeError('Invalid gradient norms: cannot estimate the relative scale')
    med = float(np.median(finite))
    summary = '\n'.join([
        f'Training samples: {count}',
        'D loaded from a late GAN checkpoint; G restored from the MSE-pretrained CNN.',
        'No model weights were modified.',
        f'Median |grad_adv|/|grad_MSE|: {med:.5g}',
        f'Median (lambda={args.weight:g}) * |grad_adv|/|grad_MSE|: {args.weight*med:.5g}',
        f'Median cosine similarity between gradients: {float(np.median(cosine)):+.4f}',
        f'Estimated lambda for a weighted gradient-norm ratio of 5%: {0.05/med:.6g}',
        f'Estimated lambda for a weighted gradient-norm ratio of 10%: {0.10/med:.6g}',
        'WARNING: estimate from few images and a late D checkpoint; not a training-trajectory measurement or stability guarantee.',
    ])
    (args.out / 'riepilogo_gradienti.txt').write_text(summary + '\n', encoding='utf-8')
    print('\n' + summary)
    print('Output:', args.out.resolve())


if __name__ == '__main__':
    main()
