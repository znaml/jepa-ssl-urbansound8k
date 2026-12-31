"""Predictive latent self-distillation (JEPA-style) model and losses."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_ssl.models.attention import HybridEncoder
from jepa_ssl.models.backbone import BACKBONE_DIM, Backbone


def build_mlp(dim: int = BACKBONE_DIM) -> nn.Sequential:
    """Projector / predictor: Linear -> LN -> GELU -> Linear -> LN. Final LN bounds embedding norm."""
    return nn.Sequential(
        nn.Linear(dim, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(),
        nn.Linear(dim * 2, dim), nn.LayerNorm(dim),
    )


class JEPA(nn.Module):
    """
    Online encoder sees tokens with a random subset replaced by a learned mask token.
    The predictor maps the pooled visible-token embedding to the target embedding
    produced by an EMA copy of the encoder (stop-gradient).

    After pretraining, keep ``online_encoder`` (the backbone is inside it).
    """

    def __init__(self, backbone: Backbone, dim: int = BACKBONE_DIM, mask_ratio: float = 0.65):
        super().__init__()
        self.dim = dim
        self.mask_ratio = mask_ratio
        self.online_encoder = HybridEncoder(backbone, dim)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.mask_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.projector_o = build_mlp(dim)
        self.predictor = build_mlp(dim)
        self.projector_t = build_mlp(dim)  # EMA only, never in the optimiser
        for p in self.projector_t.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update_ema(self, tau: float) -> None:
        for o, t in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            t.data.mul_(tau).add_((1 - tau) * o.data)
        for o, t in zip(self.projector_o.parameters(), self.projector_t.parameters()):
            t.data.mul_(tau).add_((1 - tau) * o.data)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tok = self.online_encoder(x)                              # (B, N, D)
        B, N, D = tok.shape
        mask = torch.rand(B, N, device=x.device) < self.mask_ratio
        tok = torch.where(mask.unsqueeze(-1), self.mask_token.expand(B, N, D), tok)

        vis = (~mask).float().unsqueeze(-1)                       # (B, N, 1)
        z_online = (tok * vis).sum(1) / vis.sum(1).clamp(min=1e-6)
        pred = self.predictor(self.projector_o(z_online))

        with torch.no_grad():
            z_target = self.target_encoder(x).mean(dim=1)
            proj_target = self.projector_t(z_target)
        return pred, proj_target


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cosine distance (2 - 2cos). Computed in fp32 regardless of autocast."""
    pred, target = pred.float(), target.float()
    return (2 - 2 * F.cosine_similarity(pred, target, dim=-1)).mean()


@torch.no_grad()
def collapse_stats(emb: torch.Tensor) -> tuple[float, float]:
    """Per-dimension variance on the unit sphere (near 0 = collapse) and mean raw norm."""
    emb_n = F.normalize(emb.float(), dim=-1)
    var = emb_n.var(dim=0).mean().item()
    norm = emb.float().norm(dim=1).mean().item()
    return var, norm
