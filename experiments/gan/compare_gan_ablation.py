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

GLOBAL = [('PSNR globale (dB)', 'gan_psnr_db', 1),
          ('SSIM globale', 'gan_ssim', 1),
          ('MSE globale', 'gan_mse', -1)]
MORPH = [('Central SSIM', 'ssim_centro_cnn', 1),
         ('Errore gradienti centrali', 'grad_mae_cnn', -1),
         ('RMSE profilo radiale', 'profilo_rmse_cnn', -1)]

def read_table(path, columns):
    """Read the requested columns from a previously generated metric table."""
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        miss = set(columns) | {'filename'} - set(reader.fieldnames or [])
        # Second check is deliberately explicit: groupings above should not hide missing keys.
        miss = (set(columns) | {'filename'}) - set(reader.fieldnames or [])
        if miss:
            raise ValueError(f'{path}: mancano colonne {sorted(miss)}')
        data = {}
        for row in reader:
            name = row['filename']
            if name in data:
                raise ValueError(f'{path}: filename duplicato {name}')
            data[name] = {c:float(row[c]) for c in columns}
        if not data:
            raise ValueError(f'{path}: CSV vuoto')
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
    """Parse command-line options and run the complete analysis workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True, help='CSV della run lambda=0')
    p.add_argument('--gan', type=Path, required=True, help='CSV della run lambda>0')
    p.add_argument('--control-morph', type=Path, default=None)
    p.add_argument('--gan-morph', type=Path, default=None)
    p.add_argument('--out', type=Path, default=Path('confronto_ablazione_gan'))
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args()
    if bool(args.control_morph) != bool(args.gan_morph):
        p.error('Per includere la morfologia specifica entrambi i CSV morfologici')
    if args.bootstrap < 100:
        p.error('--bootstrap deve essere almeno 100')

    specs = list(GLOBAL)
    a = read_table(args.control, [x[1] for x in GLOBAL])
    b = read_table(args.gan, [x[1] for x in GLOBAL])
    if set(a) != set(b):
        raise ValueError('I due CSV globali non contengono le stesse images')
    names = sorted(a)
    if args.control_morph:
        ac = read_table(args.control_morph, [x[1] for x in MORPH])
        bc = read_table(args.gan_morph, [x[1] for x in MORPH])
        if set(ac)!=set(bc) or set(ac)!=set(a):
            raise ValueError('I CSV morfologici non hanno le stesse images dei CSV globali')
        specs += MORPH
    else:
        ac = bc = None

    args.out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(2026)
    lines = [f'Confronto appaiato MSE fine-tuning vs GAN: {len(names)} images di validation',
             'Differenza positiva = vantaggio GAN (per gli errori: MSE controllo - GAN)',
             'Intervalli bootstrap percentile al 95% sulle images; models fissati.',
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
                      f'  MSE controllo mean={x.mean():.9f} | GAN mean={y.mean():.9f}',
                      f'  Vantaggio GAN medio={delta.mean():+.9f}, median={np.median(delta):+.9f}',
                      f'  Bootstrap 95%=[{lo:+.9f}, {hi:+.9f}]',
                      f'  GAN best/peggiore/pari={won}/{lost}/{equal}',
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
        ax.set_title(label); ax.set_xlabel('Vantaggio GAN (+ = best)'); ax.set_ylabel('Galassie'); ax.grid(alpha=.2)
    fig.suptitle('Ablation: MSE fine-tuning vs MSE + adversarial loss')
    fig.tight_layout(); fig.savefig(args.out/'differenze_appaiate.png',dpi=150);plt.close(fig)
    print('Risultati in:',args.out.resolve())

if __name__=='__main__':
    main()
