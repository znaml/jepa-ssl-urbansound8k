"""CNN encoder (no classifier head) and loader for the supervised checkpoint."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from jepa_ssl.models.blocks import DWRes, ParallelBlock

BACKBONE_DIM = 240

# Structural renames between the supervised training script and this package.
_KEY_MAP = {
    "local.": "loc.", "global_branch.": "glob.",
    "channel_gate.": "cg.", "spatial_gate.": "sg.",
    ".dw.": ".net.0.", ".pw.": ".net.1.", ".proj.": ".net.3.", ".bn.": ".net.4.",
}


class Backbone(nn.Module):
    """Input (B, 4, n_mels, T) -> output (B, 240, H', W') with no pooling or head."""

    def __init__(self, drop_path_rate: float = 0.2):
        super().__init__()
        dpr = torch.linspace(0, drop_path_rate, 9).tolist()
        self.stem = nn.Sequential(nn.Conv2d(4, 64, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(64), nn.GELU())
        self.stage1 = nn.Sequential(ParallelBlock(64), DWRes(64, dpr[0]))
        self.down1 = nn.Conv2d(64, 128, 2, stride=2, bias=False)
        self.stage2 = nn.Sequential(ParallelBlock(128), DWRes(128, dpr[1]), DWRes(128, dpr[2]))
        self.down2 = nn.Conv2d(128, BACKBONE_DIM, 2, stride=2, bias=False)
        self.stage3 = nn.Sequential(ParallelBlock(BACKBONE_DIM), DWRes(BACKBONE_DIM, dpr[3]),
                                    DWRes(BACKBONE_DIM, dpr[4]), DWRes(BACKBONE_DIM, dpr[5]))
        self.norm = nn.BatchNorm2d(BACKBONE_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.norm(x)


def _remap_keys(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        new_key = key
        for old, new in _KEY_MAP.items():
            new_key = new_key.replace(old, new)
        out[new_key] = value
    return out


def load_pretrained_backbone(ckpt_path: str | Path) -> tuple[Backbone, dict]:
    """Load encoder weights from a supervised checkpoint, dropping pooling and head keys."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Supervised checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # checkpoint holds scalars too
    remapped = _remap_keys(ckpt["model_state_dict"])

    backbone = Backbone()
    own = backbone.state_dict()
    sub = {k: v for k, v in remapped.items()
           if k in own and not k.endswith("num_batches_tracked")}
    missing, unexpected = backbone.load_state_dict(sub, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. Missing: {missing[:5]}, unexpected: {unexpected[:5]}")
    return backbone, {"epoch": ckpt.get("epoch"), "val_f1": ckpt.get("val_f1")}
