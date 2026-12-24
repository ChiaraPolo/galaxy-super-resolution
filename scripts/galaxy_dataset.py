#!/usr/bin/env python3
"""Load paired TNG-RealSR RGB images for supervised galaxy super-resolution.

Each sample contains ``lr`` (3 x 96 x 96), ``bicubic`` (3 x 192 x 192),
``hr`` (3 x 192 x 192), and ``filename``. The bicubic input is computed
with Pillow on uint8 RGB values before normalization, as in the baseline.
No random augmentations are applied."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class GalaxySRDataset(Dataset):
    """Paired LR/HR image dataset with bicubic-upscaled model input."""

    def __init__(self, root: str | Path, split: str = "train") -> None:
        """Validate split directories and pair LR/HR images by identical filenames."""
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
        root = Path(root).expanduser()
        self.lr_dir = root / split / "LR"
        self.hr_dir = root / split / "HR"
        for directory in (self.lr_dir, self.hr_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing directory: {directory}")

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
        """Return the number of paired samples in the selected dataset split."""
        return len(self.filenames)

    @staticmethod
    def _to_tensor(image: Image.Image) -> torch.Tensor:
        # Convert HWC to CHW; copy the array to keep the tensor writable.
        """Normalize uint8 RGB values to [0, 1] and arrange them in CHW order."""
        array = np.array(image, dtype=np.float32, copy=True) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        """Load an aligned LR/HR pair and compute its bicubic-upscaled input."""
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

        # Match the baseline: resize uint8 RGB before floating-point normalization,
        # then convert values from [0, 255] to [0, 1].
        bic_img = lr_img.resize(hr_img.size, resample=Image.Resampling.BICUBIC)
        return {
            "lr": self._to_tensor(lr_img),
            "bicubic": self._to_tensor(bic_img),
            "hr": self._to_tensor(hr_img),
            "filename": filename,
        }
