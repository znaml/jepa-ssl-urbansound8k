"""Ablation C: linear-probe F1 at each saved SSL checkpoint (no new SSL training)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from jepa_ssl.experiments.checkpoints import build_jepa
from jepa_ssl.training.probe import run_linear_probe
from jepa_ssl.utils.device import clear_vram
from jepa_ssl.utils.seed import set_seed


def run_maturation(cfg, *, runs_root: Path, loaders, train_df, device: torch.device,
                   out_dir: Path) -> list[dict]:
    src = Path(runs_root) / cfg.maturation.source_run / "ckpts"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for ep in cfg.maturation.checkpoints:
        ep = int(ep)
        ckpt = src / f"ep{ep:03d}.pth"
        if not ckpt.exists():
            print(f"  WARN {ckpt} not found, skipping")
            rows.append({"ssl_epoch": ep, "status": "missing"})
            continue

        set_seed(int(cfg.run.seed), deterministic=bool(cfg.run.deterministic))
        model = build_jepa(cfg, device, ckpt)
        out = run_linear_probe(model.online_encoder, loaders, train_df, cfg, device,
                               out_dir / f"ep{ep:03d}")
        rows.append({"ssl_epoch": ep, "status": "ok", "lp_val_f1": out["best_val_f1"],
                     "lp_test_f1": out["test_f1"], "lp_test_acc": out["test_acc"]})
        del model
        clear_vram(device)

    pd.DataFrame(rows).to_csv(out_dir / "maturation.csv", index=False)
    print("\n  Maturation summary")
    for r in rows:
        if r["status"] == "ok":
            print(f"    ep{r['ssl_epoch']:03d}  LP val F1 {r['lp_val_f1']:.4f}  test F1 {r['lp_test_f1']:.4f}")
    return rows
