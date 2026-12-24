# Source review and validation report

## Scope

- Nine main Python scripts under `scripts/`, eight optional scripts under `experiments/`.
- Original numerical formulas, tensor dimensions, architecture configuration, historical CSV keys and output filenames preserved.
- Public-facing Python documentation, charts, diagnostics and error messages translated to English.
- Training and held-out-test responsibilities remain distinct. The GAN scripts are explicitly optional.
- `evaluate_test.py` can run using only a CNN checkpoint, without GAN checkpoints.
- Windows installation and quick-start commands no longer rely on Bash line continuation.
- A `.gitattributes` file keeps source-code line endings consistent across systems.

## Automated checks

- Python syntax compilation for all Python files.
- Unit tests for tensor sizes, model parameter counts, zero residual at initialization, pairing/preprocessing, and evaluation-metric formulas.
- CLI `--help` smoke checks for executable scripts.
- Tiny synthetic dataset integration tests for training, validation and test evaluation (not scientific benchmarks).

## Scientific limits

- No original TNG-RealSR data or trained reference checkpoints are redistributed.
- A successful test suite does **not** certify re-creation of historical PSNR/SSIM values.
- Determinism is limited by system, library versions, hardware and training environment.
- Geometric morphology diagnostics are proxies for reconstruction similarity; RGB pixels are not calibrated surface brightness.
- Dataset split filename checks, where applicable, do not prove physical independence of underlying simulated galaxies.
- License choice remains with the author; dataset image distribution must follow the original authors' conditions.
