"""Phase 2: linear probe on a frozen SSL encoder."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim
from torch.amp import GradScaler

from jepa_ssl.models.backbone import BACKBONE_DIM
from jepa_ssl.models.heads import LinearProbeModel
from jepa_ssl.training.loops import assert_finite, evaluate, train_one_epoch
from jepa_ssl.training.schedulers import class_weights, cosine_warmup
from jepa_ssl.utils.console import JSONLogger, section


def run_linear_probe(encoder: nn.Module, loaders, train_df, cfg, device: torch.device,
                     out_dir) -> dict:
    """
    Train only the linear classifier on clean features. Model selection uses validation macro F1.
    Returns best validation F1, test macro F1, test accuracy and the test classification report.
    """
    section(f"LINEAR PROBE  [{Path(out_dir).name}]")
    assert_finite(encoder, "online_encoder")

    p = cfg.probe
    train_loader, val_loader, test_loader = loaders
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLogger(out_dir / "lp_log.json")
    best_path = out_dir / "lp_best.pth"

    model = LinearProbeModel(copy.deepcopy(encoder), BACKBONE_DIM, cfg.model.num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_df, cfg.model.num_classes).to(device))
    optimizer = optim.AdamW(model.fc.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    scheduler = cosine_warmup(optimizer, p.warmup, p.epochs)
    scaler = GradScaler(device=device.type)
    eval_ac = bool(p.get("eval_autocast", True))
    best_f1 = -1.0

    for epoch in range(1, p.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, optimizer, loss_fn, scaler, device,
                             epoch=epoch, total_epochs=p.epochs, use_mixup=False,
                             grad_clip=p.grad_clip, freeze_encoder_bn=p.freeze_encoder_bn,
                             desc="LP TR")
        scheduler.step()
        va = evaluate(model, val_loader, loss_fn, device, autocast_eval=eval_ac)

        marker = ""
        if va["f1"] > best_f1:
            best_f1 = va["f1"]
            torch.save(model.state_dict(), best_path)
            marker = "  * best"
        mm, ss = divmod(int(time.perf_counter() - t0), 60)
        print(f"  LP Ep {epoch:>2}/{p.epochs}  Tr Acc {tr['acc']:.4f}  F1 {tr['f1']:.4f}  "
              f"Loss {tr['loss']:.4f}  |  Val Acc {va['acc']:.4f}  F1 {va['f1']:.4f}  "
              f"Loss {va['loss']:.4f}  {mm:02d}:{ss:02d}{marker}")
        logger.log(dict(epoch=epoch, tr_acc=tr["acc"], tr_f1=tr["f1"], tr_loss=tr["loss"],
                        va_acc=va["acc"], va_f1=va["f1"], va_loss=va["loss"]))

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    te = evaluate(model, test_loader, loss_fn, device, report=True, autocast_eval=eval_ac)
    print(f"\n  LP TEST  Acc {te['acc']:.4f}  F1 {te['f1']:.4f}  Loss {te['loss']:.4f}\n")
    print(te["report"])
    logger.log(dict(phase="test", te_acc=te["acc"], te_f1=te["f1"], te_loss=te["loss"]))

    return {
        "best_val_f1": best_f1,
        "test_f1": te["f1"],
        "test_acc": te["acc"],
        "test_loss": te["loss"],
        "report": te["report"],
    }
