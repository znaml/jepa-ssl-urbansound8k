"""Building backbones/JEPA models and locating SSL checkpoints."""
from __future__ import annotations

from pathlib import Path

import torch

from jepa_ssl.models.backbone import BACKBONE_DIM, Backbone, load_pretrained_backbone
from jepa_ssl.models.jepa import JEPA


def build_backbone(cfg) -> Backbone:
    if cfg.model.init == "pretrained":
        backbone, meta = load_pretrained_backbone(cfg.model.pretrained_ckpt)
        print(f"  Loaded supervised backbone (epoch {meta['epoch']}, val F1 {meta['val_f1']})")
        return backbone
    print("  Random backbone initialisation")
    return Backbone()


def build_jepa(cfg, device: torch.device, state_path: str | Path | None = None) -> JEPA:
    """Build a JEPA around a fresh backbone, optionally loading saved SSL weights."""
    model = JEPA(build_backbone(cfg), dim=BACKBONE_DIM, mask_ratio=cfg.model.mask_ratio)
    if state_path is not None:
        payload = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state"])
    return model.to(device)


def ssl_run_dir(runs_root: Path, cfg) -> Path:
    """Where this config's SSL checkpoints live (its own run, or a reused run)."""
    return Path(runs_root) / (cfg.ssl.reuse_run or cfg.run.name)


def ssl_final_ckpt(runs_root: Path, cfg) -> Path:
    return ssl_run_dir(runs_root, cfg) / "ckpts" / f"ep{int(cfg.ssl.epochs):03d}.pth"
