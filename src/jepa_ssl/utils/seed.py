"""Reproducibility helpers."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch.

    ``deterministic=False`` enables cudnn.benchmark (fast, NOT bit-reproducible).
    ``deterministic=True`` also forces deterministic kernels (warns where none exist).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    # CUBLAS_WORKSPACE_CONFIG alone does nothing; PyTorch only enforces it with this switch.
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init: give each worker a distinct but reproducible NumPy/random seed."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
