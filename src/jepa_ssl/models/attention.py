"""Lightweight transformer block applied over spatial tokens of the backbone output."""
from __future__ import annotations

import torch
import torch.nn as nn

from jepa_ssl.models.backbone import BACKBONE_DIM, Backbone


class SmallAttention(nn.Module):
    def __init__(self, dim: int = BACKBONE_DIM, heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(x, x, x)
        x = self.norm1(x + a)
        return self.norm2(x + self.ff(x))


class HybridEncoder(nn.Module):
    """Backbone CNN -> 2x2 average pool -> token sequence -> per-token norm -> attention.

    Pooling halves H' and W' (2752 -> 688 tokens for a 4 s clip), which cuts attention
    cost roughly 16x with little loss of information.
    """

    def __init__(self, backbone: Backbone, dim: int = BACKBONE_DIM):
        super().__init__()
        self.backbone = backbone
        self.pre_attn_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.token_norm = nn.LayerNorm(dim)
        self.attn = SmallAttention(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pre_attn_pool(self.backbone(x))          # (B, D, H'/2, W'/2)
        tokens = feat.flatten(2).transpose(1, 2)              # (B, N, D)
        return self.attn(self.token_norm(tokens))             # (B, N, D)
