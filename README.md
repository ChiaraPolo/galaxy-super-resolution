# Residual CNNs for Galaxy Image Super-Resolution

**Supervised 2× galaxy image super-resolution with residual convolutional neural networks**, using the [TNG-RealSR](https://github.com/jiaweimmiao/TNG-RealSR) dataset. This repository reproduces the methodology of a computational project for *Machine Learning for Applied Physics and High Energy Physics*.

> **Status:** Research-code release candidate. Core and exploratory scripts are separated; English comments/docstrings describe the implementation. The numerical methods are retained, but a full scientific re-run with the original dataset and checkpoints remains necessary before a verified reproduction claim. Results shown below were obtained in the original experiments, not rerun from scratch when preparing this repository.

## Overview

The dataset contains paired low-resolution (LR, **96 × 96 × 3**) and synthetic high-resolution (HR, **192 × 192 × 3**) galaxy images. The model first upsamples LR with Pillow bicubic interpolation, then predicts an RGB residual:

```text
LR (96 × 96 RGB) -> bicubic (192 × 192 RGB) -> residual CNN -> predicted residual
                             |                                   |
                             +-----------------------------------+ -> SR (192 × 192 RGB)
```

\[I_{\mathrm{SR}} = I_{\mathrm{bicubic}} + R_\theta(I_{\mathrm{bicubic}}).\]

Our reference model contains 4 residual blocks, 32 feature channels, 3 × 3 convolutions, and **75,747 trainable parameters**. The first convolution and each residual block contain ReLU activations; there is no final output activation. All convolution strides are 1 with 1-pixel padding. The final RGB convolution is zero-initialized, making the initial output equal to bicubic interpolation.

## Main results

The following values are the reported means over **358 held-out test pairs**, evaluated after model selection. No test-set tuning was performed.

| Model | Parameters | PSNR (dB) ↑ | SSIM ↑ | Central SSIM ↑ | Central gradient MAE ↓ | Radial RGB RMSE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic | — | 25.6058 | 0.5192 | 0.6285 | 0.005045 | 0.012716 |
| Residual CNN32 | 75,747 | **26.0402** | **0.5935** | **0.6994** | **0.003647** | **0.004193** |
| Residual CNN64 | 298,947 | 26.0644 | 0.5943 | 0.7002 | 0.003602 | 0.003758 |

CNN32 improves test PSNR by approximately **0.434 dB** and SSIM by approximately **0.0743** against bicubic interpolation. CNN64 achieves only a small additional PSNR gain despite approximately four times more parameters.

**Scope:** HR targets are synthetic, not actual space-telescope photographs. RGB values are PNG intensities, not photometrically calibrated surface brightness. The radial-profile and gradient diagnostics are reconstruction-quality proxies, not validated measurements of galaxy physical parameters.

## Data source and provenance

**Dataset:** [TNG-RealSR](https://github.com/jiaweimmiao/TNG-RealSR), described by Miao et al. (2026), [DOI: 10.1088/1674-4527/ae3bdc](https://doi.org/10.1088/1674-4527/ae3bdc). The HR source imagery originates from a synthetic IllustrisTNG/RealSim_HSC workflow; LR includes observational PSF degradation and real HSC backgrounds. Data generation is performed by the dataset authors, **not by these scripts**.

Obtain the dataset from the original authors and follow their usage conditions. **Do not commit or redistribute their images through this repository without permission.**

Expected directory layout:

```text
data/TNG-RealSR/
├── train/
│   ├── LR/
│   └── HR/
├── val/
│   ├── LR/
│   └── HR/
└── test/
    ├── LR/
    └── HR/
```

The original project used 2,861 training, 358 validation, and 358 test pairs. The file pairing is based on matching PNG filenames. We checked ID overlap as derived from filenames; this does not prove complete physical independence of underlying simulated galaxies.

## Installation

Python 3.10+ is recommended. Create a fresh virtual environment, then install dependencies:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PyTorch is installed from the default package index by the command above. For CUDA-specific installation, follow [the official PyTorch instructions](https://pytorch.org/get-started/locally/) for your driver/system. The original experimental package versions were not archived as a lockfile; installing a modern version will not guarantee bit-for-bit reproduction.

## Quick start

Commands below are run from the repository root. Replace the dataset path with your local location.

**1. Inspect input data and model dimensions**

```bash
python scripts/analyze_dataset.py --data data/TNG-RealSR --out outputs/dataset
python scripts/check_cnn.py --data data/TNG-RealSR --channels 32 --blocks 4
```

**2. Evaluate the bicubic baseline (validation)**

```bash
python scripts/bicubic_baseline.py --data data/TNG-RealSR --out outputs/bicubic --split val
```

**3. Train the reference CNN32 (training/validation only)**

```bash
python scripts/train_cnn.py --data data/TNG-RealSR --out outputs/cnn32 \
  --channels 32 --blocks 4 --batch-size 2 --epochs 20 --lr 1e-4 --seed 42
```

The checkpoint is saved at `outputs/cnn32/best_cnn.pt` based on lowest validation MSE. Seed experiments also used 123 and 777 with the same configuration.

**4. Run spatial diagnostics on the validation split**

```bash
python scripts/analyze_regions.py --data data/TNG-RealSR \
  --checkpoint outputs/cnn32/best_cnn.pt --out outputs/regions
python scripts/analyze_morphology.py --data data/TNG-RealSR \
  --checkpoint outputs/cnn32/best_cnn.pt --out outputs/morphology
```

**5. Evaluate frozen models on the held-out test split (only after selection)**

```bash
python scripts/evaluate_test.py --data data/TNG-RealSR \
  --cnn outputs/cnn32/best_cnn.pt --out outputs/test_cnn32
```

Optionally train a matching CNN64 with `--channels 64` and include it using `--cnn64 outputs/cnn64/best_cnn.pt`. The test script will not overwrite an existing report directory. **Do not adjust hyperparameters or select models based on test results.**

## Metrics and evaluation details

- **Training loss:** mean squared error (MSE) across batch, spatial dimensions, and RGB channels.
- **PSNR:** per-image `-10 log10(MSE)` for normalized RGB with peak value 1; reported as the mean of per-image PSNR, not PSNR of mean MSE.
- **SSIM:** scikit-image structural similarity on RGB images, `channel_axis=2, data_range=1.0`.
- **Central SSIM:** a square 96 × 96 crop about image center.
- **Central gradient MAE:** mean absolute horizontal and vertical RGB derivative error in a geometric disk of radius 48 pixels, after Gaussian smoothing with sigma 1 pixel.
- **Radial RGB profile RMSE:** mean RGB intensity per annulus of width 4 pixels up to radius 72 pixels (18 bins), then RMSE against the HR profile. No Gaussian smoothing for this metric.
- **Evaluation convention:** model outputs are *not clipped* when calculating metrics; they are clipped to [0, 1] only for visualization.

## Scripts

See [docs/SCRIPTS.md](docs/SCRIPTS.md) for execution order, [experiments/README.md](experiments/README.md) for optional studies, and [docs/GITHUB_UPLOAD.md](docs/GITHUB_UPLOAD.md) for manual GitHub publication. Core source files are located in `scripts/`. Exploratory code is physically separated under [`experiments/`](experiments/README.md), while reusing the shared model and dataset definitions.

The original experiment also explored a gradient-based loss and adversarial fine-tuning. These eight scripts are retained under [`experiments/`](experiments/README.md) for transparency but **are not necessary** for the CNN-only results above.

## Reproducibility and limitations

- The dataset and model checkpoints are **not included**. Provide your own download and train checkpoints before running evaluation.
- This project was designed for a small-GPU environment; exact runtime and GPU requirements depend on your hardware.
- A fixed seed does not guarantee bitwise deterministic GPU computation across PyTorch/CUDA versions.
- Validation experiments guided model selection; test metrics were evaluated only after selection.
- `evaluate_test.py` preserves historical CSV keys and output filenames to maintain compatibility with the original analysis.
- The test split is used only by the explicit final evaluation script.
- The exact original environment and hash-verified published checkpoints are not yet archived, so numerical reproduction must be checked before declaring this release fully reproducible.

## References

- Miao, J. et al. (2026), *A Realistic Synthetic Galaxy Image Superresolution Dataset Based on IllustrisTNG*. [DOI](https://doi.org/10.1088/1674-4527/ae3bdc).
- Bottrell, C. et al., RealSim_HSC methodology. [DOI](https://doi.org/10.1093/mnras/stad2971).
- He, K. et al. (2016), *Deep Residual Learning for Image Recognition*. [arXiv](https://arxiv.org/abs/1512.03385).
- Kim, J. et al. (2016), *Accurate Image Super-Resolution Using Very Deep Convolutional Networks*. [arXiv](https://arxiv.org/abs/1511.04587).
- Wang, Z. et al. (2004), *Image Quality Assessment: From Error Visibility to Structural Similarity*. [DOI](https://doi.org/10.1109/TIP.2003.819861).
- Kingma, D. P. and Ba, J. (2015), *Adam: A Method for Stochastic Optimization*. [arXiv](https://arxiv.org/abs/1412.6980).

## Citation and licensing

This code is a research release candidate. **A code license has not yet been selected**, and author attribution for `CITATION.cff` should be added before publication. See [docs/PUBLICATION_CHECKLIST.md](docs/PUBLICATION_CHECKLIST.md). Cite the source dataset independently of this repository.

Paper manuscript: **in preparation**, not yet linked or assigned a DOI.

### Developer checks

Run `python -m pip install -r requirements-dev.txt` and `python -m pytest -q` for unit tests. These check basic code consistency, not numerical reproduction of the complete scientific experiment.
