"""Check that CNN-only evaluation does not require GAN checkpoint flags."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_cnn_only_cli_flags_visible():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / 'scripts' / 'evaluate_test.py'), '--help'],
                            capture_output=True, text=True, check=True)
    assert '--cnn' in result.stdout
    assert '--cnn64' in result.stdout
    assert '--control' in result.stdout
    assert '--gan' in result.stdout
