#!/usr/bin/env python3
"""Compare the exploratory adversarial-loss ablation on validation data.

This analysis is separated from the primary CNN-only conclusions."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GLOBAL = [('Global PSNR (dB)', 'gan_psnr_db', 1),
          ('Global SSIM', 'gan_ssim', 1),
          ('Global MSE', 'gan_mse', -1)]
MORPH = [('Central SSIM', 'ssim_centro_cnn', 1),
         ('Central gradient error', 'grad_mae_cnn', -1),
         ('Radial-profile RMSE', 'profilo_rmse_cnn', -1)]

def read_table(path, columns):
    """Read the requested columns from a previously generated metric table."""
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        # Require the paired image identifier and every requested metric column.
        miss = (set(columns) | {'filename'}) - set(reader.fieldnames or [])
        if miss:
            raise ValueError(f'{path}: missing columns {sorted(miss)}')
        data = {}
        for row in reader:
            name = row['filename']
            if name in data:
                raise ValueError(f'{path}: duplicate filename {name}')
            data[name] = {c:float(row[c]) for c in columns}
        if not data:
            raise ValueError(f'{path}: empty CSV')
        return data

def bootstrap_delta(d, generator, draws):
    """Estimate percentile confidence bounds by paired image resampling."""
    means = np.empty(draws)
    for i in range(0, draws, 300):
        j = min(i+300, draws)
        indices = generator.integers(0, len(d), size=(j-i, len(d)))
        means[i:j] = d[indices].mean(axis=1)
    return np.quantile(means, [.025,.975])

def main():
    """Parse experiment options and execute the recorded analysis workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True, help='CSV for the lambda=0 control run')
    p.add_argument('--gan', type=Path, required=True, help='CSV for the lambda>0 adversarial run')
    p.add_argument('--control-morph', type=Path, default=None)
    p.add_argument('--gan-morph', type=Path, default=None)
    p.add_argument('--out', type=Path, default=Path('confronto_ablazione_gan'))
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args()
    if bool(args.control_morph) != bool(args.gan_morph):
        p.error('Provide both morphological CSV files or neither')
    if args.bootstrap < 100:
        p.error('--bootstrap must be at least 100')

    specs = list(GLOBAL)
    a = read_table(args.control, [x[1] for x in GLOBAL])
    b = read_table(args.gan, [x[1] for x in GLOBAL])
    if set(a) != set(b):
        raise ValueError('The two global CSV files do not contain the same images')
    names = sorted(a)
    if args.control_morph:
        ac = read_table(args.control_morph, [x[1] for x in MORPH])
        bc = read_table(args.gan_morph, [x[1] for x in MORPH])
        if set(ac)!=set(bc) or set(ac)!=set(a):
            raise ValueError('The morphology CSV files do not match each other and the global CSV files')
        specs += MORPH
    else:
        ac = bc = None

    args.out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(2026)
    lines = [f'Paired comparison of MSE fine-tuning against GAN: {len(names)} validation images',
             'Positive differences favor GAN (for error metrics: MSE control minus GAN)',
             '95% percentile bootstrap intervals over images with fixed model weights.',
             'Does not capture training-seed variability, validation-selection bias, or multiple comparisons.']
    per_image = {n:{'filename':n} for n in names}
    plots = []
    for label, key, sign in specs:
        first = ac if key in {x[1] for x in MORPH} else a
        second = bc if key in {x[1] for x in MORPH} else b
        x = np.array([first[n][key] for n in names], dtype=float)
        y = np.array([second[n][key] for n in names], dtype=float)
        delta = sign*(y-x)
        lo, hi = bootstrap_delta(delta,rng,args.bootstrap)
        won = int((delta>1e-12).sum()); lost=int((delta< -1e-12).sum()); equal=len(delta)-won-lost
        relative = 100*(y.mean()-x.mean())/x.mean()
        lines.extend(['',label,
                      f'  MSE control mean={x.mean():.9f} | GAN mean={y.mean():.9f}',
                      f'  Mean GAN improvement={delta.mean():+.9f}, median={np.median(delta):+.9f}',
                      f'  Bootstrap 95%=[{lo:+.9f}, {hi:+.9f}]',
                      f'  GAN better/worse/equal={won}/{lost}/{equal}',
                      f'  Relative change (GAN-control)/control={relative:+.4f}%'])
        key_out = key.replace('gan_', '')
        for name,value in zip(names,delta):
            per_image[name][f'vantaggio_gan_{key_out}']=float(value)
        plots.append((label,delta))
    message='\n'.join(lines)+'\n'
    print(message)
    (args.out/'riepilogo.txt').write_text(message,encoding='utf-8')
    with (args.out/'differenze_appaiate.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=list(per_image[names[0]]))
        writer.writeheader();writer.writerows([per_image[n] for n in names])
    fig,axes=plt.subplots(1 if len(plots)==3 else 2,3,figsize=(14,4.0 if len(plots)==3 else 7.4),squeeze=False)
    for ax,(label,delta) in zip(axes.ravel(),plots):
        ax.hist(delta,bins=28,color='#4c78a8',alpha=.8)
        ax.axvline(0,color='black',linestyle='--',linewidth=1)
        ax.axvline(delta.mean(),color='#d97706',linewidth=1.5)
        ax.set_title(label); ax.set_xlabel('GAN improvement (+ = GAN better)'); ax.set_ylabel('Number of galaxies'); ax.grid(alpha=.2)
    fig.suptitle('Ablation: MSE fine-tuning vs MSE + adversarial loss')
    fig.tight_layout(); fig.savefig(args.out/'differenze_appaiate.png',dpi=150);plt.close(fig)
    print('Saved to:',args.out.resolve())

if __name__=='__main__':
    main()
