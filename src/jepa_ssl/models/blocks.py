"""CNN building blocks: stochastic depth, channel/spatial gates, residual and parallel conv blocks."""
from __future__ import annotations

import torch
import torch.nn as nn


def drop_path(x: torch.Tensor, p: float = 0.0, training: bool = False) -> torch.Tensor:
    """Stochastic depth: randomly drop whole residual branches per sample."""
    if p == 0.0 or not training:
        return x
    keep = 1.0 - p
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    return x.div(keep) * (keep + torch.rand(shape, dtype=x.dtype, device=x.device)).floor_()


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.p, self.training)


class ChannelGate(nn.Module):
    """Squeeze-and-excitation style channel attention."""

    def __init__(self, dim: int, r: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // r, bias=False), nn.ReLU(),
            nn.Linear(dim // r, dim, bias=False), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        return x * self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)


class SpatialGate(nn.Module):
    """Spatial attention from channel-wise mean and max maps."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True).values], dim=1)
        return x * torch.sigmoid(self.conv(pooled))


class DWRes(nn.Module):
    """Depthwise-separable residual block with optional stochastic depth."""

    def __init__(self, dim: int, dp: float = 0.0):
        super().__init__()
        hidden = int(dim * 1.5)
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, hidden, 1, bias=False), nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=False), nn.BatchNorm2d(dim),
        )
        self.dp = DropPath(dp) if dp > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dp(self.net(x))


class ParallelBlock(nn.Module):
    """Local (3x3) and dilated global (5x5, dilation 2) depthwise branches, fused and gated."""

    def __init__(self, dim: int):
        super().__init__()
        self.loc = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.glob = nn.Conv2d(dim, dim, 5, padding=4, dilation=2, groups=dim, bias=False)
        self.fuse = nn.Conv2d(dim * 2, dim, 1, bias=False)
        self.act = nn.GELU()
        self.cg = ChannelGate(dim)
        self.sg = SpatialGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.fuse(torch.cat([self.loc(x), self.glob(x)], dim=1)))
        return self.sg(self.cg(x))
