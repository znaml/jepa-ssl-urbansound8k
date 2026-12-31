"""Supervised baseline training, ported from the thesis script with its settings preserved:
on-the-fly noise reduction, epoch-dependent SpecAugment, RoomSimulator waveform augmentation,
no AMP, cuDNN disabled, one generator shared by the three loaders, early stopping on val F1.
"""
from __future__ import annotations

import time
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
from torch.amp import GradScaler
from torch.utils.data import DataLoader, Dataset

from jepa_ssl.data.features import FeatureSpec, extract_features
from jepa_ssl.models.supervised import SupervisedClassifier
from jepa_ssl.training.loops import evaluate, train_one_epoch
from jepa_ssl.training.schedulers import class_weights, cosine_warmup
from jepa_ssl.utils.console import JSONLogger, section
from jepa_ssl.utils.seed import seed_worker


def build_supervised_waveform_augment():
    try:
        from audiomentations import (AddGaussianNoise, Compose, PitchShift, RoomSimulator,
                                     TimeStretch)
    except ImportError as exc:  # pragma: no cover
        raise ImportError("RoomSimulator needs `pyroomacoustics`; pin the version used for the thesis run.") from exc
    return Compose([
        AddGaussianNoise(0.001, 0.01, p=0.4),
        TimeStretch(0.9, 1.1, p=0.3),
        PitchShift(-3, 3, p=0.3),
        RoomSimulator(p=0.3),
    ])


def specaug_schedule(epoch: int, max_epochs: int) -> tuple[int, int, float]:
    """(freq width, time width, probability): (24,48) -> (12,24) at 50% -> off at 80% of training."""
    f, t = 24, 48
    if epoch >= max_epochs * 0.5:
        f, t = 12, 24
    if epoch >= max_epochs * 0.8:
        f, t = 0, 0
    return f, t, 1.0


class SupervisedDataset(Dataset):
    """Loads, denoises and featurises on the fly (no cache), exactly as the baseline script."""

    def __init__(self, df: pd.DataFrame, audio_root: Path, spec: FeatureSpec, train: bool,
                 max_epochs: int = 100, wave_aug=None):
        self.df, self.audio_root, self.spec = df.reset_index(drop=True), Path(audio_root), spec
        self.train, self.max_epochs, self.wave_aug, self.epoch = train, max_epochs, wave_aug, 0

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        y, _ = librosa.load(self.audio_root / f"fold{row.fold}" / row.slice_file_name,
                            sr=self.spec.sample_rate)
        y = librosa.util.fix_length(y, size=self.spec.max_samples)
        y = nr.reduce_noise(y=y, sr=self.spec.sample_rate)
        if self.train:
            y = self.wave_aug(samples=y, sample_rate=self.spec.sample_rate)
            feat = extract_features(y, self.spec, spec_aug=True,
                                    mask_params=specaug_schedule(self.epoch, self.max_epochs))
        else:
            feat = extract_features(y, self.spec)
        return feat, int(row.classID)


def run_supervised(cfg, train_df, val_df, test_df, audio_root, device: torch.device, out_dir) -> dict:
    s = cfg.supervised
    section("SUPERVISED BASELINE")
    torch.set_num_threads(int(s.torch_threads))
    torch.backends.cudnn.enabled = bool(s.cudnn_enabled)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "supervised_baseline_best.pth"
    logger = JSONLogger(out_dir / "supervised_log.json")

    spec = FeatureSpec.from_config(cfg.data)       # contrast_resize must be 'interpolate'
    train_ds = SupervisedDataset(train_df, audio_root, spec, True, int(s.epochs),
                                 build_supervised_waveform_augment())
    val_ds = SupervisedDataset(val_df, audio_root, spec, False)
    test_ds = SupervisedDataset(test_df, audio_root, spec, False)

    g = torch.Generator().manual_seed(int(cfg.run.seed))   # shared by all three loaders, as in the thesis run
    bs, nw = int(s.batch_size), int(s.num_workers)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw,
                              worker_init_fn=seed_worker, generator=g, prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw,
                            worker_init_fn=seed_worker, generator=g, prefetch_factor=1)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw,
                             worker_init_fn=seed_worker, generator=g, prefetch_factor=1)

    model = SupervisedClassifier(cfg.model.num_classes, s.drop_path_rate).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_df, cfg.model.num_classes).to(device),
                                  label_smoothing=s.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    scheduler = cosine_warmup(optimizer, int(s.warmup), int(s.epochs))
    scaler = GradScaler(device=device.type, enabled=False)   # no AMP in the baseline

    best_f1, patience = 0.0, 0
    for epoch in range(1, int(s.epochs) + 1):
        train_ds.epoch = epoch      # non-persistent workers pick this up each epoch
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, optimizer, loss_fn, scaler, device, epoch=epoch,
                             total_epochs=int(s.epochs), use_mixup=True, mixup_alpha=s.mixup_alpha,
                             grad_clip=s.grad_clip, amp=False, desc="SUP TR")
        va = evaluate(model, val_loader, loss_fn, device, autocast_eval=False)
        scheduler.step()
        if va["f1"] > best_f1:
            best_f1, patience, mark = va["f1"], 0, "  * best"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(), "val_f1": best_f1}, best_path)
        else:
            patience += 1
            mark = f"  {patience}/{int(s.patience)}"
            if patience >= int(s.patience):
                print(f"  Early stopping at epoch {epoch}")
                break
        mm, ss = divmod(int(time.perf_counter() - t0), 60)
        print(f"  Ep {epoch:>3}  LR {scheduler.get_last_lr()[0]:.2e}  Tr F1 {tr['f1']:.4f}  "
              f"Val Acc {va['acc']:.4f}  F1 {va['f1']:.4f}  {mm:02d}:{ss:02d}{mark}")
        logger.log(dict(epoch=epoch, tr_f1=tr["f1"], tr_loss=tr["loss"], va_acc=va["acc"],
                        va_f1=va["f1"], va_loss=va["loss"], lr=scheduler.get_last_lr()[0]))

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    te = evaluate(model, test_loader, loss_fn, device, report=True, autocast_eval=False)
    print(f"\n  TEST  Acc {te['acc']:.4f}  F1 {te['f1']:.4f}\n{te['report']}")
    return {"best_epoch": ckpt["epoch"], "best_val_f1": ckpt["val_f1"], "test_f1": te["f1"],
            "test_acc": te["acc"], "report": te["report"], "checkpoint": str(best_path)}
