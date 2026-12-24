#!/usr/bin/env python3
"""Exploratory GAN fine-tuning and its MSE-only control experiment.

Setting the adversarial weight to zero provides a training control.
Retained for experimental traceability, not the main reported results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

# Allow direct execution from the repository root without installing a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity

from cnn_model import GalaxySRCNN
from galaxy_dataset import GalaxySRDataset
from gan_model import ConditionalPatchDiscriminator


def choose_device(name):
    """Select the requested CPU or CUDA device, validating CUDA availability."""
    if name == 'cpu':
        return torch.device('cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available, use --device cpu')
    return torch.device('cuda' if name == 'cuda' or (name == 'auto' and torch.cuda.is_available()) else 'cpu')


def validate(model, loader, device, max_batches=None):
    """Evaluate the current model on the validation split without updating weights."""
    model.eval()
    count, mse_sum, psnr_sum = 0, 0.0, 0.0
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            bic = batch['bicubic'].to(device)
            hr = batch['hr'].to(device)
            sr = model(bic)
            mse = (sr - hr).square().mean((1, 2, 3))
            psnr = -10 * torch.log10(mse.clamp_min(1e-12))
            count += mse.numel()
            mse_sum += mse.sum().item()
            psnr_sum += psnr.sum().item()
            if max_batches is not None and i >= max_batches:
                break
    return mse_sum / count, psnr_sum / count


def train_epoch(G, D, train_set, device, opt_g, opt_d, bce, args, epoch):
    """Run one epoch of mini-batch optimization and return mean training loss."""
    G.train()
    D.train()
    generator = torch.Generator().manual_seed(args.seed + 1009 * epoch)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        generator=generator, num_workers=args.num_workers,
                        pin_memory=(device.type == 'cuda'))
    totals = dict(d=0., mse=0., adv=0., g=0., real=0., fake=0.)
    images = 0
    for n, batch in enumerate(loader, 1):
        bic = batch['bicubic'].to(device, non_blocking=True)
        hr = batch['hr'].to(device, non_blocking=True)
        count = bic.shape[0]

        # 1. Train D to distinguish real (bic, HR) from generated (bic, G(bic)) pairs.
        # Detaching the fake image prevents this discriminator step from updating G.
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake_detached = G(bic)
        logits_real = D(bic, hr)
        logits_fake = D(bic, fake_detached)
        loss_d = 0.5 * (bce(logits_real, torch.ones_like(logits_real)) +
                        bce(logits_fake, torch.zeros_like(logits_fake)))
        if not torch.isfinite(loss_d):
            raise RuntimeError(f'Non-finite discriminator loss, epoch={epoch}, batch={n}')
        loss_d.backward()
        opt_d.step()
        real_score = torch.sigmoid(logits_real.detach()).mean().item()
        fake_score = torch.sigmoid(logits_fake.detach()).mean().item()
        del fake_detached, logits_real, logits_fake

        # 2. Update G using pixel MSE plus the non-saturating adversarial loss.
        # D weights are frozen in this step; gradients still flow through D to G.
        D.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        sr = G(bic)
        gen_logits = D(bic, sr)
        loss_mse = nn.functional.mse_loss(sr, hr)
        loss_adv = bce(gen_logits, torch.ones_like(gen_logits))
        loss_g = loss_mse + args.adv_weight * loss_adv
        if not torch.isfinite(loss_g):
            raise RuntimeError(f'Non-finite generator loss, epoch={epoch}, batch={n}')
        loss_g.backward()
        opt_g.step()
        D.requires_grad_(True)

        for key, value in (('d',loss_d.item()), ('mse',loss_mse.item()),
                           ('adv',loss_adv.item()), ('g',loss_g.item()),
                           ('real',real_score), ('fake',fake_score)):
            totals[key] += value * count
        images += count
        if args.max_train_batches is not None and n >= args.max_train_batches:
            break
    return {key: v / images for key, v in totals.items()}


def get_metrics(image, target):
    """Compute reconstruction quality measures for an image prediction."""
    diff = np.asarray(image, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    mse = float(np.mean(diff * diff))
    psnr = float(-10 * np.log10(max(mse, 1e-12)))
    ssim = float(structural_similarity(target, image, channel_axis=2, data_range=1.0))
    return mse, psnr, ssim


def hwc(t):
    """Convert an image tensor to a height-width-channel NumPy array."""
    return t.detach().cpu().permute(1,2,0).numpy()


def evaluate_and_save(G, pretrained, loader, device, out, max_batches=None):
    """Calculate per-image metrics and write validation tables and figures."""
    G.eval(); pretrained.eval()
    rows = []
    examples = []
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            bic = batch['bicubic'].to(device)
            gan = G(bic).cpu()
            cnn = pretrained(bic).cpu()
            for k, filename in enumerate(batch['filename']):
                hr_np = hwc(batch['hr'][k])
                arrs = {'bicubic':hwc(batch['bicubic'][k]),
                        'cnn':hwc(cnn[k]), 'gan':hwc(gan[k])}
                row = {'filename':filename}
                for name, x in arrs.items():
                    mse, psnr, ssim = get_metrics(x, hr_np)
                    row.update({name+'_mse':mse, name+'_psnr_db':psnr, name+'_ssim':ssim})
                rows.append(row)
                if len(examples) < 3:
                    examples.append((filename, arrs['bicubic'], arrs['cnn'], arrs['gan'], hr_np))
            if max_batches is not None and i >= max_batches:
                break
    csv_file = out / 'metriche_val_per_immagine.csv'
    with csv_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    lines = [f'Validation: {len(rows)} images (NO test)',
             'Metrics on RGB /255 are NOT clipped; RGB SSIM channel_axis=2; data_range=1.']
    if max_batches is not None:
        lines.append('TECHNICAL SMOKE TEST on a subset: do NOT report these values as scientific results.')
    for prefix in ('bicubic', 'cnn', 'gan'):
        lines.append(f'\n{prefix.upper()}')
        for name in ('mse','psnr_db','ssim'):
            values = np.asarray([r[f'{prefix}_{name}'] for r in rows])
            std = values.std(ddof=1) if len(values) > 1 else 0.
            lines.append(f'  {name:8s} mean={values.mean():.6f} std={std:.6f} median={np.median(values):.6f}')
    psnr_delta = np.mean([r['gan_psnr_db'] - r['cnn_psnr_db'] for r in rows])
    lines.append(f'\nDelta PSNR GAN-CNN: {psnr_delta:+.5f} dB')
    report = '\n'.join(lines) + '\n'
    (out / 'riepilogo_val.txt').write_text(report, encoding='utf-8')
    print('\n' + report)
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3.2 * len(examples)), squeeze=False)
    for i, (filename, bic, cnn, gan, hr) in enumerate(examples):
        for j, (img, title) in enumerate(zip((bic,cnn,gan,hr), ('Bicubic','CNN pretraining','GAN','HR target'))):
            axes[i,j].imshow(np.clip(img,0,1))
            axes[i,j].set_title(title if i==0 else '')
            axes[i,j].axis('off')
        axes[i,0].set_ylabel(filename, fontsize=9)
    fig.suptitle('Validation examples: clipping for visualization ONLY')
    fig.tight_layout(); fig.savefig(out / 'esempi_gan.png',dpi=150); plt.close(fig)


def write_history(history, out):
    """Persist the recorded optimization history and its summary figures."""
    if not history:
        return
    with (out / 'storia_gan.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader(); writer.writerows(history)
    epochs = [r['epoch'] for r in history]
    fig, axes = plt.subplots(1,3,figsize=(14,3.8))
    axes[0].plot(epochs,[r['val_mse'] for r in history],'o-')
    axes[0].set_title('Validation MSE (G)')
    axes[1].plot(epochs,[r['val_psnr_db'] for r in history],'o-')
    axes[1].set_title('Validation PSNR (G)')
    for key in ('train_d','train_g_mse','train_g_adv','train_g_total'):
        vals = np.asarray([r[key] for r in history], dtype=float)
        ok = np.isfinite(vals)
        if ok.any():
            axes[2].plot(np.asarray(epochs)[ok], vals[ok], 'o-', label=key)
    axes[2].set_title('Losses on different scales')
    if axes[2].lines:
        axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.25); ax.set_xlabel('Epoch')
    fig.tight_layout(); fig.savefig(out/'curve_gan.png',dpi=150); plt.close(fig)


def save_generator(G, path, channels, blocks, epoch, val_mse, kind):
    """Store generator weights and training metadata as a checkpoint."""
    torch.save({'state_dict':G.state_dict(),'channels':channels,'blocks':blocks,
                'epoch':epoch,'val_mse':val_mse,'kind':kind}, path)


def main():
    """Parse experiment options and execute the recorded analysis workflow."""
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--pretrained', type=Path, required=True,help='Pretrained CNN checkpoint (typically 32 channels)')
    p.add_argument('--out',type=Path,default=Path('risultati_gan'))
    p.add_argument('--resume',type=Path,default=None,help='Previous gan_last.pt checkpoint; --epochs is the total epoch count')
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--channels',type=int,default=32)
    p.add_argument('--blocks',type=int,default=4)
    p.add_argument('--disc-channels',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--lr-g',type=float,default=1e-5)
    p.add_argument('--lr-d',type=float,default=1e-4)
    p.add_argument('--adv-weight',type=float,default=1e-3, help='Adversarial weight; 0 uses MSE-only generator loss (D is still trained)')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--max-train-batches',type=int,default=None,help='TECHNICAL SMOKE TEST')
    p.add_argument('--max-val-batches',type=int,default=None,help='TECHNICAL SMOKE TEST')
    args = p.parse_args()
    if (any(n <= 0 for n in (args.channels,args.blocks,args.disc_channels,args.batch_size,args.epochs,
                               args.lr_g,args.lr_d)) or args.adv_weight < 0 or args.num_workers < 0):
        p.error('Channel counts, epochs and learning rates must be positive; adv-weight may be zero but not negative')
    for n in (args.max_train_batches,args.max_val_batches):
        if n is not None and n < 1:
            p.error('max-*-batches must be positive')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = choose_device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        print('GPU:',torch.cuda.get_device_name(0))
    args.out = args.out.expanduser()
    args.pretrained = args.pretrained.expanduser()
    if not args.pretrained.is_file():
        p.error(f'CNN checkpoint not found: {args.pretrained}')
    if (args.out/'gan_last.pt').exists() and args.resume is None:
        p.error(f'{args.out}/gan_last.pt already exists: use a new --out path or --resume to avoid overwriting')
    args.out.mkdir(parents=True,exist_ok=True)
    train_set=GalaxySRDataset(args.data,'train')
    val_set=GalaxySRDataset(args.data,'val')
    val_loader=DataLoader(val_set,batch_size=args.batch_size,shuffle=False,
                          num_workers=args.num_workers,pin_memory=(device.type=='cuda'))

    source=torch.load(args.pretrained,map_location='cpu',weights_only=True)
    if source.get('channels') != args.channels or source.get('blocks') != args.blocks:
        p.error(f"The pretrained checkpoint has {source.get('channels')} channels and {source.get('blocks')} blocks, incompatible with the requested generator")
    pretrained=GalaxySRCNN(args.channels,args.blocks).to(device)
    pretrained.load_state_dict(source['state_dict'])
    pretrained.eval()
    G=GalaxySRCNN(args.channels,args.blocks).to(device)
    G.load_state_dict(source['state_dict'])
    D=ConditionalPatchDiscriminator(args.disc_channels).to(device)
    opt_g=torch.optim.Adam(G.parameters(),lr=args.lr_g,betas=(0.5,0.999))
    opt_d=torch.optim.Adam(D.parameters(),lr=args.lr_d,betas=(0.5,0.999))
    bce=nn.BCEWithLogitsLoss()
    config={k:getattr(args,k) for k in ('channels','blocks','disc_channels','batch_size','lr_g','lr_d',
                                       'adv_weight','seed')}
    best_mse=float('inf'); start=1; history=[]
    if args.resume is not None:
        ck=torch.load(args.resume.expanduser(),map_location=device,weights_only=True)
        if ck['config'] != config:
            p.error(f'Resume configuration mismatch: {ck["config"]} vs {config}')
        G.load_state_dict(ck['generator_state_dict'])
        D.load_state_dict(ck['discriminator_state_dict'])
        opt_g.load_state_dict(ck['optimizer_g'])
        opt_d.load_state_dict(ck['optimizer_d'])
        start=ck['epoch']+1
        best_mse=ck['best_mse']
        history=ck['history']
        if ck['epoch'] >= args.epochs:
            p.error(f"Checkpoint already at epoch {ck['epoch']}; --epochs must be greater")
        if args.max_train_batches is not None or args.max_val_batches is not None:
            p.error('Do not resume training with max-*-batches enabled')
        # Restore saved RNG state to make training resumption more reproducible.
        torch.set_rng_state(ck['rng_cpu'].cpu())
        if device.type=='cuda' and ck.get('rng_cuda') is not None:
            torch.cuda.set_rng_state(ck['rng_cuda'].cpu())
        print(f"Resuming from checkpoint, starting epoch={start}")
    else:
        initial_mse,initial_psnr=validate(G,val_loader,device,args.max_val_batches)
        history.append(dict(epoch=0,train_d=float('nan'),train_g_mse=float('nan'),
                            train_g_adv=float('nan'),train_g_total=float('nan'),
                            d_real_prob=float('nan'),d_fake_prob=float('nan'),
                            val_mse=initial_mse,val_psnr_db=initial_psnr))
        print(f'Initial CNN: val MSE={initial_mse:.6f}, PSNR={initial_psnr:.4f} dB')

    print(f'Train={len(train_set)}; Val={len(val_set)} (test split not accessed)')
    print(f'G: {sum(p.numel() for p in G.parameters()):,} parameters; '
          f'D: {sum(p.numel() for p in D.parameters()):,} parameters')
    print(f'G loss = MSE + {args.adv_weight:g} * BCE_adv; lrG={args.lr_g:g}, lrD={args.lr_d:g}, batch={args.batch_size}')
    if args.max_train_batches or args.max_val_batches:
        print('*** TECHNICAL SMOKE TEST: limited batches; metrics are NOT scientific results ***')

    for epoch in range(start,args.epochs+1):
        stats=train_epoch(G,D,train_set,device,opt_g,opt_d,bce,args,epoch)
        val_mse,val_psnr=validate(G,val_loader,device,args.max_val_batches)
        row=dict(epoch=epoch,train_d=stats['d'],train_g_mse=stats['mse'],
                 train_g_adv=stats['adv'],train_g_total=stats['g'],
                 d_real_prob=stats['real'],d_fake_prob=stats['fake'],
                 val_mse=val_mse,val_psnr_db=val_psnr)
        history.append(row)
        if val_mse < best_mse:
            best_mse=val_mse
            save_generator(G,args.out/'best_gan_mse.pt',args.channels,args.blocks,epoch,val_mse,'gan_best_val_mse')
        save_generator(G,args.out/'final_gan.pt',args.channels,args.blocks,epoch,val_mse,'gan_last_epoch')
        torch.save(dict(generator_state_dict=G.state_dict(), discriminator_state_dict=D.state_dict(),
                        optimizer_g=opt_g.state_dict(),optimizer_d=opt_d.state_dict(),
                        epoch=epoch,best_mse=best_mse,history=history,config=config,
                        rng_cpu=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state() if device.type=='cuda' else None),
                   args.out/'gan_last.pt')
        write_history(history,args.out)
        print(f"Epoch {epoch}/{args.epochs} | train D={stats['d']:.5f} "
              f"| G MSE={stats['mse']:.6f} adv={stats['adv']:.5f} "
              f"| D(real)={stats['real']:.3f} D(fake)={stats['fake']:.3f} "
              f"| val MSE={val_mse:.6f} PSNR={val_psnr:.4f} dB",flush=True)

    evaluate_and_save(G,pretrained,val_loader,device,args.out,args.max_val_batches)
    print('Files saved to:',args.out.resolve())
    print('For analyze_morphology.py use:',(args.out/'final_gan.pt').resolve())


if __name__=='__main__':
    main()
