# Exploratory experiments (optional)

These scripts document the historical experimentation that followed the
**MSE-trained residual CNN** study. They are **not prerequisites** for the
main benchmark results and should not be mixed into the primary test table.

## Alternative reconstruction losses

Located in [`alternative_losses/`](alternative_losses/):

- `train_cnn_gradient_loss.py` trains a CNN with an additional gradient term.
- `compare_loss_morphology.py` compares the metrics of alternative-loss runs.

## Adversarial fine-tuning

Located in [`gan/`](gan/):

- `gan_model.py` defines a conditional PatchGAN discriminator.
- `train_gan.py` fine-tunes a pretrained CNN generator adversarially.
- `train_gan_control.py` provides a controlled MSE/adversarial comparison.
- `diagnose_gan_gradients.py` measures the relative gradient magnitudes.
- `compare_gan_ablation.py` analyzes the adversarial-loss ablation.
- `compare_cnn_gan.py` compares reconstruction metrics for exploratory models.

All experiments require additional checkpoints, input tables, or run-specific
configuration as indicated by their own `--help` messages. Their reported
results are exploratory and must not be interpreted as the CNN32/CNN64 test
results in the README.

Run from the repository root; for example:

```bash
python experiments/alternative_losses/train_cnn_gradient_loss.py --help
python experiments/gan/train_gan.py --help
```

The exploratory training scripts import the unchanged, shared CNN definition and
dataset loader from `scripts/` using a local source-directory path. The default
Python path is not a dependency: a separately installed Python package is not
required.

**Historical output compatibility:** some output filenames and CSV keys retain
the Italian names used in the original experiments. This is intentional so
historical saved tables can be compared without changing the scientific analysis.

## Experimental status

These scripts are preserved as **exploratory research code**. Do not infer
that their outputs were used to select the CNN-only reported test results.
Reproducing the original experimental values requires the relevant training
checkpoints, source dataset, and compatible software environment. Optional
training paths were checked with `--help` and small synthetic-data smoke tests,
but have not been independently validated on TNG-RealSR.
