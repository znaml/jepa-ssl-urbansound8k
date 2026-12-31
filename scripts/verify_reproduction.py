#!/usr/bin/env python
"""Check the thesis numbers against the saved artifacts, in three independent ways.

CHECK 1  Re-evaluate every saved checkpoint (supervised, LP, FT) on folds 9/10 and compare with
         the thesis tables. Identical weights + identical features must give identical numbers,
         so any difference exposes a feature/preprocessing/library drift. This is the strongest
         reproducibility statement that is actually achievable.
CHECK 2  Read the saved maturation JSON and compare with thesis Table 4.1 (artifact vs document).
CHECK 3  Evaluate the supervised checkpoint under BOTH contrast-channel resizers, to show whether
         the zoom/interpolate difference between the baseline and SSL pipelines matters.

Exit status is non-zero if any entry is a MISMATCH.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from jepa_ssl.config import load_config
from jepa_ssl.data.cache import FeatureCache
from jepa_ssl.data.dataset import UrbanSoundDataset
from jepa_ssl.data.features import FeatureSpec
from jepa_ssl.data.splits import load_metadata, make_splits
from jepa_ssl.models.attention import HybridEncoder
from jepa_ssl.models.backbone import BACKBONE_DIM, Backbone
from jepa_ssl.models.heads import FineTuneModel, LinearProbeModel
from jepa_ssl.models.supervised import load_supervised_classifier
from jepa_ssl.training.loops import evaluate
from jepa_ssl.utils.device import describe_device, get_device
from jepa_ssl.utils.environment import snapshot


def _status(computed: float, ref: float, close: float) -> str:
    if abs(round(computed, 4) - ref) < 1e-6:
        return "EXACT"
    return "CLOSE" if abs(computed - ref) <= close else "MISMATCH"


def _worst(statuses: list[str]) -> str:
    return max(statuses, key=["EXACT", "CLOSE", "MISMATCH"].index)


class Evaluator:
    def __init__(self, cfg, data_root: Path, cache_dir: Path, device: torch.device):
        self.cfg, self.data_root, self.cache_dir, self.device = cfg, data_root, cache_dir, device
        _, self.val_df, self.test_df = make_splits(load_metadata(data_root), cfg.data)
        self._loaders: dict[str, tuple[DataLoader, DataLoader]] = {}
        self.loss_fn = nn.CrossEntropyLoss()

    def loaders(self, spec: FeatureSpec):
        key = spec.fingerprint()
        if key not in self._loaders:
            cache = FeatureCache(self.cache_dir, spec)
            for df, name in ((self.val_df, "val"), (self.test_df, "test")):
                cache.build(df, self.data_root / "audio", desc=f"Caching {name} [{spec.contrast_resize}]")
            mk = lambda df: DataLoader(
                UrbanSoundDataset(df, audio_root=self.data_root / "audio", cache=cache),
                batch_size=int(self.cfg.data.batch_size), shuffle=False,
                num_workers=int(self.cfg.data.num_workers))
            self._loaders[key] = (mk(self.val_df), mk(self.test_df))
        return self._loaders[key]

    @torch.no_grad()
    def run(self, model: nn.Module, spec: FeatureSpec, autocast_eval: bool) -> dict:
        val_loader, test_loader = self.loaders(spec)
        model = model.to(self.device).eval()
        va = evaluate(model, val_loader, self.loss_fn, self.device, autocast_eval=autocast_eval)
        te = evaluate(model, test_loader, self.loss_fn, self.device, autocast_eval=autocast_eval)
        return {"val_f1": va["f1"], "test_f1": te["f1"], "test_acc": te["acc"]}


def _build(kind: str) -> nn.Module:
    enc = HybridEncoder(Backbone(), BACKBONE_DIM)
    return (LinearProbeModel if kind == "lp" else FineTuneModel)(enc, BACKBONE_DIM, 10)


def check_supervised(ev: Evaluator, ref: dict, ckpt: Path, spec: FeatureSpec, close: float) -> list[dict]:
    rows = []
    model = load_supervised_classifier(ckpt)
    for variant in ("interpolate", "zoom"):
        vspec = dataclasses.replace(spec, contrast_resize=variant)
        m = ev.run(model, vspec, autocast_eval=False)
        role = "thesis pipeline" if variant == "interpolate" else "diagnostic (SSL pipeline's features)"
        st = _worst([_status(m["test_f1"], ref["test_f1"], close), _status(m["val_f1"], ref["val_f1"], close),
                     _status(m["test_acc"], ref["test_acc"], close)]) if variant == "interpolate" else "INFO"
        rows.append({"id": f"supervised [{variant}]", "role": role, "status": st, **m,
                     "ref_test_f1": ref["test_f1"], "ref_val_f1": ref["val_f1"], "ref_test_acc": ref["test_acc"]})
    return rows


def check_checkpoints(ev: Evaluator, entries: list[dict], legacy: Path, spec: FeatureSpec,
                      only: set[str] | None, close: float) -> list[dict]:
    rows = []
    for e in entries:
        if only and e["id"] not in only:
            continue
        path = legacy / e["path"]
        if not path.exists():
            rows.append({"id": e["id"], "status": "MISSING", "path": str(path)})
            continue
        model = _build(e["kind"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        m = ev.run(model, spec, autocast_eval=True)
        st = _worst([_status(m["test_f1"], e["test_f1"], close), _status(m["val_f1"], e["val_f1"], close),
                     _status(m["test_acc"], e["test_acc"], close)])
        rows.append({"id": e["id"], "status": st, **m, "ref_test_f1": e["test_f1"],
                     "ref_val_f1": e["val_f1"], "ref_test_acc": e["test_acc"], "path": str(path)})
    return rows


def check_maturation_json(path: Path, ref: dict) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for tag, label in ref["json_tags"].items():
        for i, ep in enumerate(ref["epochs"]):
            entry = data.get(tag, {}).get(f"epoch_{ep:03d}")
            if entry is None:
                rows.append({"id": f"{label} ep{ep}", "status": "MISSING"})
                continue
            val = max(h["va_f1"] for h in entry["history"])
            st = _worst([_status(entry["best_test_f1"], ref[label]["test"][i], 0.0),
                         _status(val, ref[label]["val"][i], 0.0)])
            rows.append({"id": f"{label} ep{ep}", "status": st, "val_f1": val,
                         "test_f1": entry["best_test_f1"], "ref_val_f1": ref[label]["val"][i],
                         "ref_test_f1": ref[label]["test"][i]})
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path("data/UrbanSound8K"))
    p.add_argument("--legacy-run-dir", type=Path, default=None,
                   help="Folder holding the ORIGINAL run directories (e.g. jepa_ssl_run/).")
    p.add_argument("--supervised-ckpt", type=Path, default=Path("checkpoints/supervised_backbone.pth"))
    p.add_argument("--maturation-json", type=Path, default=None,
                   help="Original representation_maturation_35mask.json.")
    p.add_argument("--reference", type=Path, default=Path("results/thesis_reference.json"))
    p.add_argument("--config", type=Path, default=Path("configs/exp1_pretrained_mask065.yaml"))
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--only", nargs="+", default=None, help="Restrict to these checkpoint ids.")
    p.add_argument("--close", type=float, default=0.003,
                   help="Max |diff| still labelled CLOSE (about one flipped prediction).")
    p.add_argument("--out", type=Path, default=Path("results/verification_report.json"))
    args = p.parse_args(argv)

    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    cfg = load_config(args.config)
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")
    spec = FeatureSpec.from_config(cfg.data)          # zoom: what the SSL pipeline uses
    ev = Evaluator(cfg, args.data_root, args.cache_dir, device)

    report: dict = {"environment": snapshot(), "checks": {}}
    if args.supervised_ckpt.exists():
        report["checks"]["supervised"] = check_supervised(ev, ref["supervised"], args.supervised_ckpt, spec, args.close)
    else:
        print(f"skip supervised: {args.supervised_ckpt} not found")
    if args.legacy_run_dir:
        report["checks"]["checkpoints"] = check_checkpoints(
            ev, ref["checkpoints"], args.legacy_run_dir, spec, set(args.only) if args.only else None, args.close)
    if args.maturation_json and args.maturation_json.exists():
        report["checks"]["maturation_json"] = check_maturation_json(args.maturation_json, ref["maturation"])

    bad = 0
    for name, rows in report["checks"].items():
        print(f"\n== {name} ==")
        print(f"{'id':<28}{'status':<10}{'test F1':>9}{'(ref)':>9}{'val F1':>9}{'(ref)':>9}")
        for r in rows:
            f = lambda k: f"{r[k]:.4f}" if k in r else "-"
            print(f"{r['id']:<28}{r['status']:<10}{f('test_f1'):>9}{f('ref_test_f1'):>9}"
                  f"{f('val_f1'):>9}{f('ref_val_f1'):>9}")
            bad += r["status"] in ("MISMATCH",)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nReport -> {args.out}   (MISMATCH entries: {bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
