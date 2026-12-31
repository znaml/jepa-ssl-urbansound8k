"""Phase 1: predictive latent self-distillation pretraining."""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from jepa_ssl.models.backbone import BACKBONE_DIM
from jepa_ssl.models.jepa import JEPA, collapse_stats, cosine_loss
from jepa_ssl.utils.console import JSONLogger, section
from jepa_ssl.utils.device import vram_str


def run_pretrain(backbone: nn.Module, loaders, cfg, device: torch.device, out_dir) -> dict:
    """
    Train JEPA on clean features. Saves ``ckpts/epNNN.pth`` every epoch.

    NaN guard: a batch with a non-finite loss is skipped (backward and step are not run)
    and counted, so one unstable batch cannot corrupt the rest of training.
    Schedules: AdamW + cosine LR (lr -> lr * lr_min_factor), EMA momentum rising from tau_base to tau_max.
    """
    s = cfg.ssl
    train_loader, val_loader = loaders
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLogger(out_dir / "ssl_log.json")

    section(f"SSL PRETRAINING  [{cfg.run.name}]  mask_ratio={cfg.model.mask_ratio:.0%}")
    model = JEPA(backbone, dim=BACKBONE_DIM, mask_ratio=cfg.model.mask_ratio).to(device)
    print(f"  Online encoder params : {sum(p.numel() for p in model.online_encoder.parameters()):,}")
    print(f"  VRAM after load       : {vram_str(device)}\n")

    enc_params = list(model.online_encoder.parameters())
    head_params = list(model.projector_o.parameters()) + list(model.predictor.parameters())
    optimizer = optim.AdamW(
        [{"params": enc_params, "weight_decay": s.weight_decay},
         {"params": head_params, "weight_decay": 0.0}],
        lr=s.lr,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=s.epochs, eta_min=s.lr * s.lr_min_factor
    )
    scaler = GradScaler(device=device.type)
    nan_total = 0
    val_loss = float("nan")

    for epoch in range(1, s.epochs + 1):
        progress = epoch / s.epochs
        tau = min(s.tau_max, 1.0 - (1.0 - s.tau_base) * (math.cos(math.pi * progress) + 1) / 2)

        model.train()
        tot_loss, n_valid, embeddings = 0.0, 0, []
        t0 = time.perf_counter()
        for x, _ in tqdm(train_loader, desc=f"  SSL Ep {epoch:>3}/{s.epochs}", leave=False, unit="batch"):
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type):
                pred, target = model(x)
            loss = cosine_loss(pred, target)            # outside autocast: explicit fp32

            if not torch.isfinite(loss):
                nan_total += 1
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), s.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            model.update_ema(tau)

            tot_loss += loss.item()
            n_valid += 1
            embeddings.append(pred.detach().cpu())

        scheduler.step()
        train_loss = tot_loss / max(n_valid, 1)
        lr_now = scheduler.get_last_lr()[0]

        model.eval()
        val_sum, n_val = 0.0, 0
        with torch.no_grad():
            for x, _ in val_loader:
                with autocast(device_type=device.type):
                    p, t = model(x.to(device, non_blocking=True))
                vl = cosine_loss(p, t)
                if torch.isfinite(vl):
                    val_sum += vl.item()
                    n_val += 1
        val_loss = val_sum / max(n_val, 1)

        if embeddings:
            var, norm = collapse_stats(torch.cat(embeddings, 0))
        else:
            var, norm = float("nan"), float("nan")
        collapse_flag = " COLLAPSE?" if var < 1e-3 else ""
        nan_flag = f" NaN-batches={nan_total}" if nan_total else ""
        elapsed = time.perf_counter() - t0
        mm, ss = divmod(int(elapsed), 60)

        print(f"  SSL Ep {epoch:>3}/{s.epochs}  Tr {train_loss:.4f}  Val {val_loss:.4f}  "
              f"Var {var:.3e}  Norm {norm:.3f}  LR {lr_now:.2e}  tau {tau:.4f}  "
              f"{mm:02d}:{ss:02d}  VRAM {vram_str(device)}{collapse_flag}{nan_flag}")

        logger.log(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                        embed_var=var, embed_norm=norm, tau=tau, lr=lr_now,
                        nan_batches=nan_total, elapsed_sec=elapsed))
        torch.save({"epoch": epoch, "state": model.state_dict()}, ckpt_dir / f"ep{epoch:03d}.pth")

    print(f"\n  SSL complete [{cfg.run.name}]  NaN batches skipped: {nan_total}")
    return {"nan_batches": nan_total, "final_val_loss": val_loss}
