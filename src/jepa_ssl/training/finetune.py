"""Phase 3: end-to-end fine-tuning, optionally initialised from the linear-probe head (LP-FT)."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim
from torch.amp import GradScaler

from jepa_ssl.models.backbone import BACKBONE_DIM
from jepa_ssl.models.heads import FineTuneModel
from jepa_ssl.training.loops import assert_finite, evaluate, train_one_epoch
from jepa_ssl.training.schedulers import class_weights, cosine_warmup
from jepa_ssl.utils.console import JSONLogger, section


def run_finetune(encoder: nn.Module, loaders, train_df, cfg, device: torch.device,
                 out_dir, head_init: dict | None = None) -> dict:
    """
    Unfreeze the encoder and train end-to-end with augmented training data.
    Differential learning rates: encoder at ``lr``, head at ``lr * head_lr_mult``.
    If ``head_init`` ({'fc.weight', 'fc.bias'}) is given, the head starts from the probe (LP-FT).
    """
    f = cfg.finetune
    section(f"FULL FINE-TUNE  [{Path(out_dir).name}]  lp_init={head_init is not None}")
    assert_finite(encoder, "online_encoder")

    train_loader, val_loader, test_loader = loaders
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLogger(out_dir / "ft_log.json")
    best_path = out_dir / "ft_best.pth"

    model = FineTuneModel(copy.deepcopy(encoder), BACKBONE_DIM, cfg.model.num_classes).to(device)
    if head_init is not None:
        print("  Injecting probe weights into the fine-tune head (LP-FT).")
        model.head[1].load_state_dict({"weight": head_init["fc.weight"], "bias": head_init["fc.bias"]})

    loss_fn = nn.CrossEntropyLoss(
        weight=class_weights(train_df, cfg.model.num_classes).to(device),
        label_smoothing=f.label_smoothing,
    )
    optimizer = optim.AdamW([
        {"params": model.encoder.parameters(), "lr": f.lr, "weight_decay": f.weight_decay},
        {"params": model.head.parameters(), "lr": f.lr * f.head_lr_mult, "weight_decay": 0.0},
    ])
    scheduler = cosine_warmup(optimizer, f.warmup, f.epochs)
    scaler = GradScaler(device=device.type)
    best_f1 = -1.0

    for epoch in range(1, f.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, optimizer, loss_fn, scaler, device,
                             epoch=epoch, total_epochs=f.epochs, use_mixup=True,
                             mixup_alpha=f.mixup_alpha, grad_clip=f.grad_clip, desc="FT TR")
        scheduler.step()
        va = evaluate(model, val_loader, loss_fn, device)
        lr_now = scheduler.get_last_lr()[0]

        marker = ""
        if va["f1"] > best_f1:
            best_f1 = va["f1"]
            torch.save(model.state_dict(), best_path)
            marker = "  * best"
        mm, ss = divmod(int(time.perf_counter() - t0), 60)
        print(f"  FT Ep {epoch:>2}/{f.epochs}  LR {lr_now:.2e}  Tr Acc {tr['acc']:.4f}  "
              f"F1 {tr['f1']:.4f}  Loss {tr['loss']:.4f}  |  Val Acc {va['acc']:.4f}  "
              f"F1 {va['f1']:.4f}  Loss {va['loss']:.4f}  {mm:02d}:{ss:02d}{marker}")
        logger.log(dict(epoch=epoch, lr=lr_now, tr_acc=tr["acc"], tr_f1=tr["f1"], tr_loss=tr["loss"],
                        va_acc=va["acc"], va_f1=va["f1"], va_loss=va["loss"]))

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    te = evaluate(model, test_loader, loss_fn, device, report=True)
    print(f"\n  FT TEST  Acc {te['acc']:.4f}  F1 {te['f1']:.4f}  Loss {te['loss']:.4f}\n")
    print(te["report"])
    logger.log(dict(phase="test", te_acc=te["acc"], te_f1=te["f1"], te_loss=te["loss"]))

    return {
        "best_val_f1": best_f1,
        "test_f1": te["f1"],
        "test_acc": te["acc"],
        "test_loss": te["loss"],
        "report": te["report"],
    }
