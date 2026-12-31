"""Record the software/hardware environment next to every run (numbers depend on it)."""
from __future__ import annotations

import platform
import sys
from importlib import metadata

import torch

_PACKAGES = ("torch", "torchaudio", "numpy", "scipy", "pandas", "scikit-learn", "librosa", "numba",
             "noisereduce", "audiomentations", "pyroomacoustics", "soundfile", "pyyaml")


def snapshot() -> dict:
    def _ver(name: str):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: _ver(name) for name in _PACKAGES},
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
