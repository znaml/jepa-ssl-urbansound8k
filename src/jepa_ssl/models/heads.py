"""Downstream heads: frozen-encoder linear probe and end-to-end fine-tune model."""
from __future__ import annotations

import torch
import torch.nn as nn

from jepa_ssl.models.attention import HybridEncoder


class LinearProbeModel(nn.Module):
    """Frozen encoder + linear classifier on mean-pooled tokens."""

    def __init__(self, encoder: HybridEncoder, dim: int, num_classes: int):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self.encoder(x).mean(dim=1)
        return self.fc(z)


class FineTuneModel(nn.Module):
    """Unfrozen encoder + dropout + linear classifier. ``head[1]`` is the Linear layer."""

    def __init__(self, encoder: HybridEncoder, dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x).mean(dim=1))
