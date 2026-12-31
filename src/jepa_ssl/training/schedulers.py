"""Learning-rate schedules and class-weight computation."""
from __future__ import annotations

import math

import pandas as pd
import torch
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup(optimizer: torch.optim.Optimizer, warmup: int, total: int) -> LambdaLR:
    """Linear warmup for ``warmup`` epochs, then cosine decay to 1% of the base LR."""
    def factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, total - warmup)
        return 0.01 + 0.5 * (1 - 0.01) * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, factor)


def class_weights(df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights computed on the training split only, normalised to mean 1."""
    counts = df["classID"].value_counts().sort_index()
    total = len(df)
    w = torch.tensor(
        [total / (num_classes * counts.get(i, 1)) for i in range(num_classes)],
        dtype=torch.float32,
    )
    return w / w.mean()
