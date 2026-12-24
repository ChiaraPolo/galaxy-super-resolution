#!/usr/bin/env python3
"""Evaluate frozen residual CNN checkpoints on the held-out test split.

The primary workflow compares bicubic, CNN32, and optional CNN64.
Optional historical GAN-related comparisons are retained behind flags.
The test split must only be used after architecture/checkpoint selection.
Metrics use RGB float32 / 255 without numerical clipping and include
paired bootstrap confidence intervals across test images."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader

from cnn_model import GalaxySRCNN
from galaxy_dataset import GalaxySRDataset
from analyze_morphology import masks, central_ssim, profile, gradient_xy, grad_mae, to_hwc

METRICS = (
    ('mse', -1), ('psnr_db', 1), ('ssim', 1),
    ('ssim_centro', 1), ('grad_mae_centro', -1), ('profilo_rmse', -1),
)


def load_model(path, device):
    """Restore a frozen model from a saved CNN checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing checkpoint: {path}')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if not all(key in ck for key in ('state_dict', 'channels', 'blocks')):
        raise KeyError(f'{path}: checkpoint must contain state_dict, channels and blocks')
    model = GalaxySRCNN(channels=int(ck['channels']), num_blocks=int(ck['blocks']))
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(device).eval()
    return model, ck


def sha256_file(path):
    """Compute a SHA-256 checksum for checkpoint provenance."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics_for(pred, target, region):
    """Compute global and spatially resolved metrics for one reconstructed image."""
    roi, circle, rings, _ = region
    d = pred.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(d * d))
    psnr_db = float(-10 * np.log10(max(mse, 1e-12)))
    ssim = float(structural_similarity(target, pred, channel_axis=2, data_range=1.0))
    ssim_centro = central_ssim(pred, target, roi)
    p = profile(pred, rings)
    t = profile(target, rings)
    profilo_rmse = float(np.sqrt(np.mean((p-t)**2)))
    dx,dy = gradient_xy(pred, sigma=1.0)
    hx,hy = gradient_xy(target, sigma=1.0)
    grad_mae_centro = grad_mae(dx,dy,hx,hy,circle)
    return dict(mse=mse, psnr_db=psnr_db, ssim=ssim,
                ssim_centro=ssim_centro, grad_mae_centro=grad_mae_centro,
                profilo_rmse=profilo_rmse)


def bootstrap_delta(delta, rng, draws=5000):
    """Estimate percentile confidence bounds by paired image resampling."""
    means = np.empty(draws, dtype=np.float64)
    for i in range(0, draws, 250):
        j = min(i+250, draws)
        idx = rng.integers(0, len(delta), size=(j-i, len(delta)))
        means[i:j] = delta[idx].mean(axis=1)
    return np.quantile(means, [.025,.975])


def mean_std(vals):
    """Return the sample mean and sample standard deviation."""
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def plot_examples(data, models, device, indices, out):
    """Save side-by-side reconstructions for selected example images."""
    names = ['bicubica'] + list(models) + ['HR']
    fig, axes = plt.subplots(len(indices), len(names),
                             figsize=(3.3*len(names), 3.2*len(indices)), squeeze=False)
    for row, index in enumerate(indices):
        example = data[index]
        input_tensor = example['bicubic'].unsqueeze(0).to(device)
        pictures = {'bicubica':to_hwc(example['bicubic'])}
        with torch.no_grad():
            for name,model in models.items():
                pictures[name] = to_hwc(model(input_tensor)[0])
        pictures['HR'] = to_hwc(example['hr'])
        for col,name in enumerate(names):
            ax=axes[row,col]
            ax.imshow(np.clip(pictures[name],0,1), interpolation='nearest')
            if row==0: ax.set_title(name)
            if col==0: ax.set_ylabel(example['filename'],fontsize=8)
            ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('TEST: examples selected before any metric measurements; clipping for visualization only')
    fig.tight_layout()
    fig.savefig(out/'esempi_test.png',dpi=150)
    plt.close(fig)


def main():
    """Evaluate frozen checkpoints on test once, saving paired comparisons."""
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--cnn',required=True,type=Path,help='CNN32 seed42')
    p.add_argument('--control',default=None,type=Path,help='Optional historical MSE fine-tuning control')
    p.add_argument('--gan',default=None,type=Path,help='Optional historical GAN checkpoint')
    p.add_argument('--cnn64',default=None,type=Path,help='Optional CNN64 width comparison')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--expect',type=int,default=358,help='Expected number of TEST images')
    args=p.parse_args()
    if args.batch_size < 1 or args.expect < 1: p.error('batch-size/expect must be positive')
    if args.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA is not available')
    device=torch.device('cuda' if args.device=='cuda' or
                        (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
    out=args.out.expanduser()
    if (out/'riepilogo_test.txt').exists():
        p.error(f'{out}/riepilogo_test.txt already exists: do not repeat or revise selection after test evaluation')
    out.mkdir(parents=True,exist_ok=True)
    ck_paths = {'CNN32': args.cnn.expanduser()}
    if args.cnn64 is not None:
        ck_paths['CNN64'] = args.cnn64.expanduser()
    if args.control is not None:
        ck_paths['MSE_control'] = args.control.expanduser()
    if args.gan is not None:
        ck_paths['GAN'] = args.gan.expanduser()
    models={}
    manifest=[]
    for name,path in ck_paths.items():
        m,ck=load_model(path,device)
        models[name]=m
        manifest.append(f'{name}: {path.resolve()} | sha256={sha256_file(path)} | '
                        f'channels={ck["channels"]}, blocks={ck["blocks"]}, '
                        f'epoch={ck.get("epoch","n/a")}, kind={ck.get("kind","n/a")}')
    data=GalaxySRDataset(args.data.expanduser(),'test')
    if len(data)!=args.expect:
        raise ValueError(f'Test set contains {len(data)} images, expected {args.expect}')
    loader=DataLoader(data,batch_size=args.batch_size,shuffle=False,num_workers=0)
    # Choose example indices without examining images or metrics; fixed random seed.
    indices=sorted(np.random.default_rng(2026).choice(len(data),size=min(3,len(data)),replace=False).tolist())
    rows=[]
    region=None
    print(f'TEST evaluation: {len(data)} images, frozen models: {list(models)}')
    print('No model weights are updated.')
    with torch.inference_mode():
        for batch in loader:
            bic=batch['bicubic'].to(device)
            outputs={name:model(bic).cpu() for name,model in models.items()}
            for i,filename in enumerate(batch['filename']):
                hr=to_hwc(batch['hr'][i])
                if region is None:
                    region=masks(hr.shape[0],hr.shape[1],radius=48,halfwidth=48,max_r=72,dr=4)
                imgs={'bicubica':to_hwc(batch['bicubic'][i])}
                imgs.update({name:to_hwc(t[i]) for name,t in outputs.items()})
                row={'filename':filename}
                for name,img in imgs.items():
                    for key,v in metrics_for(img,hr,region).items():
                        row[f'{name}_{key}']=v
                rows.append(row)
    if len(rows)!=len(data): raise RuntimeError('Incomplete evaluation')
    csv_path=out/'metriche_test_per_immagine.csv'
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    rng=np.random.default_rng(2026)
    all_names=['bicubica']+list(models)
    lines=['FINAL TEST-SET EVALUATION -- no training or tuning',
           f'Test images: {len(rows)} | filenames are matched within the test split',
           'RGB float32 /255; predictions are NOT clipped; SSIM data_range=1, channel_axis=2.',
           'Central SSIM on a 96x96 crop; RGB gradient MAE in the disk r=48, sigma=1;',
           'mean RGB radial profiles, annuli width 4px, r<72px (not calibrated photometry).',
           '95% bootstrap CIs over images at fixed model weights; seed variation not included.',
           'Use only after all architecture and checkpoint decisions are finalized on validation.',
           '', 'CHECKPOINTS AND IDENTIFIERS']+manifest+['','MEANS +/- STANDARD DEVIATIONS ACROSS IMAGES']
    for name in all_names:
        lines.append(f'\n{"bicubic" if name == "bicubica" else name}')
        for metric,_ in METRICS:
            vals=np.array([r[f'{name}_{metric}'] for r in rows])
            m,s=mean_std(vals)
            lines.append(f'  {metric:20s}: {m:.9f} +/- {s:.9f} (median {np.median(vals):.9f})')
    comparisons = [('CNN32', 'bicubica')]
    if 'CNN64' in models:
        comparisons.append(('CNN64', 'CNN32'))
    if 'MSE_control' in models:
        comparisons.append(('MSE_control', 'CNN32'))
    if 'GAN' in models:
        comparisons.append(('GAN', 'CNN32'))
        if 'MSE_control' in models:
            comparisons.append(('GAN', 'MSE_control'))
    lines += ['','PAIRED COMPARISONS; positive means the left-hand model is better']
    for first,second in comparisons:
        lines.append(f'\n{first} vs {"bicubic" if second == "bicubica" else second}')
        for metric,sign in METRICS:
            x=np.array([r[f'{first}_{metric}'] for r in rows],dtype=float)
            y=np.array([r[f'{second}_{metric}'] for r in rows],dtype=float)
            delta=sign*(x-y)
            lo,hi=bootstrap_delta(delta,rng)
            lines.append(f'  {metric:20s}: Δ={delta.mean():+.9f} | CI95 [{lo:+.9f},{hi:+.9f}] '
                         f'| better {int((delta>0).sum())}/{len(delta)}')
    message='\n'.join(lines)+'\n'
    (out/'riepilogo_test.txt').write_text(message,encoding='utf-8')
    print(message)
    plot_examples(data,models,device,indices,out)
    print('Saved:',csv_path,out/'riepilogo_test.txt',out/'esempi_test.png')
    print('Preselected example indices:',indices)


if __name__=='__main__':
    main()
