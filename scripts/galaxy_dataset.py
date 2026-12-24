#!/usr/bin/env python3
"""Paired TNG-RealSR RGB dataset for supervised super-resolution.

Each sample contains four entries:
    lr:       low-resolution RGB tensor, shape (3, 96, 96)
    bicubic:  upscaled RGB tensor, shape (3, 192, 192)
    hr:       high-resolution target RGB tensor, shape (3, 192, 192)
    filename: matching source filename

Bicubic resizing is performed on uint8 Pillow images *before* conversion
into float32 tensors normalized to [0, 1], matching the original baseline.
No random data augmentation is applied. The HR targets are synthetic images
supplied by the dataset authors, not calibrated telescope measurements.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class GalaxySRDataset(Dataset):
    """Load exactly paired LR/HR PNG files from one dataset split.

    Expected layout: ``root/{train,val,test}/{LR,HR}/filename.png``.
    Images are paired using identical filenames, not approximate matching.
    """

    def __init__(self, root: str | Path, split: str = "train") -> None:
        """Require matching LR/HR filenames and store pairs in sorted order."""
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
        root = Path(root).expanduser()
        self.lr_dir = root / split / "LR"
        self.hr_dir = root / split / "HR"
        for directory in (self.lr_dir, self.hr_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing directory: {directory}")

        # Strict matching prevents LR/HR target mismatches during training.
        lr_names = {p.name for p in self.lr_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
        hr_names = {p.name for p in self.hr_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
        if not lr_names:
            raise ValueError(f"No PNG images found in {self.lr_dir}")
        if lr_names != hr_names:
            raise ValueError(
                f"Mismatched LR/HR pairs: only LR={sorted(lr_names - hr_names)[:5]}, "
                f"only HR={sorted(hr_names - lr_names)[:5]}"
            )
        self.filenames = sorted(lr_names)

    def __len__(self) -> int:
        """Return the number of LR/HR pairs in the selected split."""
        return len(self.filenames)

    @staticmethod
    def _to_tensor(image: Image.Image) -> torch.Tensor:
        """Convert RGB uint8 HWC data to normalized float32 CHW format."""
        # Copy into a writable array before creating a PyTorch tensor.
        array = np.array(image, dtype=np.float32, copy=True) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        """Load an LR/HR pair and create its x2 bicubic model input."""
        filename = self.filenames[index]
        with Image.open(self.lr_dir / filename) as image:
            if image.mode != "RGB":
                raise ValueError(f"Non-RGB LR image: {filename} ({image.mode})")
            lr_img = image.copy()
        with Image.open(self.hr_dir / filename) as image:
            if image.mode != "RGB":
                raise ValueError(f"Non-RGB HR image: {filename} ({image.mode})")
            hr_img = image.copy()

        if hr_img.size != (2 * lr_img.width, 2 * lr_img.height):
            raise ValueError(f"Incompatible dimensions for {filename}: LR={lr_img.size}, HR={hr_img.size}")

        # Preserve the experimental preprocessing order: Pillow bicubic
        # interpolation on uint8 RGB, followed by float32 normalization.
        bic_img = lr_img.resize(hr_img.size, resample=Image.Resampling.BICUBIC)
        return {
            "lr": self._to_tensor(lr_img),
            "bicubic": self._to_tensor(bic_img),
            "hr": self._to_tensor(hr_img),
            "filename": filename,
        }
