# Script map and execution order

The main scripts are run from the repository root as
`python scripts/<name>.py ...`. Their relative order follows the original
project workflow, not an ordering requirement imposed by Python.

| Stage | Script | Description | Split |
|---|---|---|---|
| 01 | `analyze_dataset.py` | Inspect LR/HR pairs, sizes and RGB distributions | Descriptive checks |
| 02 | `bicubic_baseline.py` | Compute interpolation baseline and visual comparisons | Validation by default |
| 03 | `galaxy_dataset.py` | Shared PyTorch dataset and bicubic input preparation | Selected split |
| 04 | `cnn_model.py` | Residual CNN architecture | No dataset access |
| 05 | `check_cnn.py` | Parameter/tensor initialization sanity check | Sample from dataset |
| 06 | `train_cnn.py` | Supervised MSE CNN training and model selection | Train + validation |
| 07 | `analyze_regions.py` | Central/peripheral regional PSNR | Validation |
| 08 | `analyze_morphology.py` | Central SSIM, gradient MAE, radial intensity RMSE | Validation |
| 09 | `evaluate_test.py` | Frozen-checkpoint final metrics and paired bootstrap | Test only |

## Exploratory / optional scripts

See [`experiments/README.md`](../experiments/README.md) for all eight optional
scripts, their purposes, and the directory structure. Exploratory results
should be reported separately from the main CNN-only study.

## Historical output compatibility

Some generated CSV field names and filenames retain Italian identifiers. They
are preserved to avoid breaking comparisons with archived results; Python
source comments, function documentation, and public-facing descriptions are
written in English.
