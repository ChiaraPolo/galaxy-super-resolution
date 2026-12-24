"""Unit checks that do not require downloading TNG-RealSR."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from cnn_model import GalaxySRCNN  # noqa: E402
from galaxy_dataset import GalaxySRDataset  # noqa: E402
from analyze_morphology import masks, profile, gradient_xy, grad_mae  # noqa: E402


def test_parameter_counts_and_initial_residual():
    for channels, expected in ((32, 75_747), (64, 298_947)):
        model = GalaxySRCNN(channels=channels, num_blocks=4)
        assert sum(p.numel() for p in model.parameters()) == expected
        x = torch.rand(1, 3, 32, 32)
        with torch.no_grad():
            assert torch.equal(model(x), x)


def test_synthetic_dataset_uses_identical_pillow_bicubic(tmp_path):
    for split in ("train", "val", "test"):
        for resolution in ("LR", "HR"):
            (tmp_path / split / resolution).mkdir(parents=True)
        rng = np.random.default_rng(42)
        lr = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
        hr = rng.integers(0, 255, (192, 192, 3), dtype=np.uint8)
        Image.fromarray(lr).save(tmp_path / split / "LR" / "example.png")
        Image.fromarray(hr).save(tmp_path / split / "HR" / "example.png")
    item = GalaxySRDataset(tmp_path, "val")[0]
    expected = np.asarray(Image.fromarray(lr).resize((192,192), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    assert item["bicubic"].shape == (3, 192, 192)
    assert np.allclose(item["bicubic"].permute(1, 2, 0).numpy(), expected)


def test_radial_profile_and_gradient_zero_error():
    image = np.ones((192, 192, 3), dtype=np.float32) * 0.2
    _, disk, annuli, centers = masks(192, 192, radius=48, halfwidth=48, max_r=72, dr=4)
    assert len(annuli) == 18
    assert len(centers) == 18
    assert np.allclose(profile(image, annuli), 0.2)
    gx, gy = gradient_xy(image, sigma=1)
    assert grad_mae(gx, gy, gx, gy, disk) == 0.0
