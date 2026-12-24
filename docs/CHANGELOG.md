# Changelog

## Reviewed research-code candidate — 2026-12-24

This version supersedes the original 27-file Stage 1 archive already uploaded
under `main` and the separate two-file documentation patch.

### Documentation and cross-platform usability

- English comments and docstrings throughout the core and optional experiments.
- Standardized user-facing plot labels, CLI help and error messages in English.
- Preserved historical Italian output CSV column names and filenames for backwards compatibility.
- Windows PowerShell examples use standalone commands rather than Bash `\` continuations.
- Added `CITATION.cff` with the software author's name and repository URL, without a paper DOI.
- Added `.gitattributes` for stable LF source text and extended `.gitignore` for historical output folders.
- Added update instructions that do not repeat repository initialization.

### Correctness and scientific provenance

- Retained 32-channel/64-channel residual CNN model architecture, zero-initialized
  final convolution, RGB bicubic preprocessing, MSE/Adam training and validation
  checkpoint selection.
- Retained evaluation conventions: RGB normalization, unclipped predictions,
  per-image PSNR and SSIM, center-crop SSIM, disk-based gradient MAE and mean
  RGB annulus-profile RMSE.
- Corrected an inaccurate statement suggesting that the test evaluation code
  automatically checks galaxy identity overlap across splits.
- Corrected a misleading gradient-loss method docstring (gradient-only term,
  combined with pixel MSE by the training loop).
- Removed a redundant overwritten preliminary CSV-column validation line from
  the optional GAN ablation comparator.

### Verification

- Ten automated unit tests passed.
- Syntax checked for all Python files.
- All fourteen executable scripts returned their `--help` documentation.
- End-to-end synthetic smoke tests passed for the baseline, dataset analysis,
  model check, CNN training, regional and morphological diagnostics, CNN-only test
  evaluation, optional gradient loss, optional GAN training/control and the
  optional comparison/diagnostic scripts. These are execution tests on artificial
  images, **not** scientific benchmarks.

### Outstanding before public release

- A software license is not yet selected.
- Historical results have not been independently reproduced on original TNG-RealSR
  data with archived model checkpoints or an exact historical package environment.
- No dataset image, pretrained weight or fictional manuscript DOI is provided.
