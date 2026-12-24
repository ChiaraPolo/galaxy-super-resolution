"""Scientific invariants independent of the TNG-RealSR download.

These tests verify specific modeling and evaluation conventions. They cannot
certify the archived results without the original images and checkpoints.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from galaxy_dataset import GalaxySRDataset  # noqa: E402
from cnn_model import GalaxySRCNN  # noqa: E402
from train_cnn import image_metrics, validate_epoch  # noqa: E402
from analyze_morphology import masks, profile, gradient_xy, grad_mae, central_ssim  # noqa: E402
from analyze_regions import make_regions, mse_masked, psnr  # noqa: E402
from evaluate_test import metrics_for  # noqa: E402


def test_residual_cnn_keeps_spatial_shape_and_signed_output():
    model = GalaxySRCNN(channels=32, num_blocks=4)
    x = torch.rand(2, 3, 32, 32)
    assert model(x).shape == x.shape
    assert torch.equal(model(x), x), "Zero-initialized tail must reproduce bicubic input"
    with torch.no_grad():
        model.tail.bias.copy_(torch.tensor([-0.2, 0.0, 0.2]))
    result = model(x)
    assert torch.allclose(result[:, 0], x[:, 0] - 0.2, atol=1e-6)
    assert torch.allclose(result[:, 2], x[:, 2] + 0.2, atol=1e-6)


def test_radial_profile_is_one_mean_rgb_value_per_annulus():
    roi, circle, rings, centers = masks(192, 192, 48, 48, 72, 4)
    assert roi == (slice(48, 144), slice(48, 144))
    assert centers.tolist() == list(np.arange(2, 72, 4))
    assert len(rings) == 18
    assert all(ring.any() for ring in rings)
    assert np.all(circle <= np.logical_or.reduce(rings))
    image = np.zeros((192, 192, 3), dtype=np.float32)
    image[..., 0] = 0.6
    image[..., 1] = 0.3
    # The per-pixel RGB arithmetic mean is (0.6 + 0.3 + 0.0) / 3.
    assert np.allclose(profile(image, rings), 0.3)


def test_gradient_error_uses_two_components_and_all_rgb_channels():
    arr = np.zeros((192, 192, 3), dtype=np.float32)
    arr[..., 0] = np.arange(192)[None, :] / 191
    arr[..., 1] = np.arange(192)[:, None] / 191
    _, disk, _, _ = masks(192, 192, 48, 48, 72, 4)
    dx, dy = gradient_xy(arr, 1.0)
    assert grad_mae(dx, dy, dx, dy, disk) == 0
    assert grad_mae(dx + 0.1, dy - 0.3, dx, dy, disk) == pytest.approx(0.2)


def test_metric_conventions_and_unclipped_predictions():
    target = np.full((192, 192, 3), 0.5, dtype=np.float32)
    # Deliberately use values above 1 to test the no-clipping convention.
    pred = np.full((192, 192, 3), 1.5, dtype=np.float32)
    mse, psnr_db, _ = image_metrics(pred, target)
    assert mse == pytest.approx(1.0)
    assert psnr_db == pytest.approx(0.0)
    region = masks(192, 192, 48, 48, 72, 4)
    metrics = metrics_for(pred, target, region)
    assert metrics['mse'] == pytest.approx(1.0)
    assert metrics['psnr_db'] == pytest.approx(0.0)
    assert metrics['profilo_rmse'] == pytest.approx(1.0)
    assert metrics['grad_mae_centro'] == pytest.approx(0.0)
    assert central_ssim(target, target, region[0]) == pytest.approx(1.0)


def test_regional_psnr_matches_masked_mse():
    image = np.full((3, 192, 192), 0.4, dtype=np.float64)
    target = np.full((3, 192, 192), 0.5, dtype=np.float64)
    center, periphery = make_regions(192, 192, 48, 72)
    assert np.any(center) and np.any(periphery)
    assert np.count_nonzero(center & periphery) == 0
    assert mse_masked(image, target, center) == pytest.approx(0.01)
    assert psnr(mse_masked(image, target, periphery)) == pytest.approx(20.0)


def test_missing_or_unmatched_pairs_fail_fast(tmp_path):
    lr = tmp_path / 'train' / 'LR'
    hr = tmp_path / 'train' / 'HR'
    lr.mkdir(parents=True)
    hr.mkdir(parents=True)
    Image.fromarray(np.zeros((96, 96, 3), dtype=np.uint8)).save(lr / 'only_lr.png')
    with pytest.raises(ValueError, match='Mismatched LR/HR'):
        GalaxySRDataset(tmp_path, 'train')
    with pytest.raises(ValueError, match='split'):
        GalaxySRDataset(tmp_path, 'unknown')
