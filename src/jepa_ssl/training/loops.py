"""Shared supervised train and evaluation loops (used by the probe and fine-tune)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

CLASS_NAMES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music",
]


class NonFiniteError(RuntimeError):
    """Raised when a module holds NaN or Inf parameters."""


def assert_finite(module: nn.Module, name: str) -> None:
    for pname, p in module.named_parameters():
        if not torch.isfinite(p).all():
            raise NonFiniteError(f"Non-finite weights in {name}: {pname}")


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module, scaler: GradScaler, device: torch.device, *,
                    epoch: int, total_epochs: int, use_mixup: bool, mixup_alpha: float = 0.4,
                    grad_clip: float | None = 1.0, freeze_encoder_bn: bool = False,
                    amp: bool = True, desc: str = "TRAIN") -> dict:
    """One supervised epoch. Optional AMP, optional gradient clipping (None = off), optional mixup."""
    model.train()
    if freeze_encoder_bn and hasattr(model, "encoder"):
        model.encoder.eval()

    tot_loss, tot, preds, targets = 0.0, 0, [], []
    pbar = tqdm(loader, desc=f"  Ep {epoch:>2}/{total_epochs} {desc}", leave=False, unit="batch")
    for x, y in pbar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=amp):
            if use_mixup and np.random.random() > 0.5:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                idx = torch.randperm(x.size(0), device=device)
                out = model(lam * x + (1 - lam) * x[idx])
                loss = lam * loss_fn(out, y) + (1 - lam) * loss_fn(out, y[idx])
            else:
                out = model(x)
                loss = loss_fn(out, y)
        scaler.scale(loss).backward()
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        n = x.size(0)
        tot_loss += loss.item() * n
        tot += n
        preds.extend(out.argmax(1).detach().cpu().numpy())
        targets.extend(y.cpu().numpy())
        pbar.set_postfix(loss=f"{tot_loss / tot:.4f}")

    return {
        "acc": accuracy_score(targets, preds),
        "f1": f1_score(targets, preds, average="macro", zero_division=0),
        "loss": tot_loss / max(tot, 1),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device, *,
             report: bool = False, autocast_eval: bool = True) -> dict:
    model.eval()
    tot_loss, tot, preds, targets = 0.0, 0, [], []
    for x, y in tqdm(loader, desc="  EVAL", leave=False, unit="batch"):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=autocast_eval):
            out = model(x)
            loss = loss_fn(out, y)
        n = x.size(0)
        tot_loss += loss.item() * n
        tot += n
        preds.extend(out.argmax(1).cpu().numpy())
        targets.extend(y.cpu().numpy())

    text = None
    if report:
        text = classification_report(targets, preds, target_names=CLASS_NAMES,
                                     digits=4, zero_division=0)
    return {
        "acc": accuracy_score(targets, preds),
        "f1": f1_score(targets, preds, average="macro", zero_division=0),
        "loss": tot_loss / max(tot, 1),
        "report": text,
    }
