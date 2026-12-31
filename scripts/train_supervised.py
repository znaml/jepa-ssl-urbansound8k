#!/usr/bin/env python
"""Train the supervised baseline (produces the checkpoint the SSL experiments start from)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jepa_ssl.config import load_config, save_config
from jepa_ssl.data.splits import load_metadata, make_splits
from jepa_ssl.training.supervised import run_supervised
from jepa_ssl.utils.device import describe_device, get_device
from jepa_ssl.utils.environment import snapshot
from jepa_ssl.utils.seed import set_seed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the supervised baseline.")
    p.add_argument("--config", type=Path, default=Path("configs/supervised_baseline.yaml"))
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    overrides = list(args.set) + ([f"run.seed={args.seed}"] if args.seed is not None else [])
    cfg = load_config(args.config, overrides)
    if cfg.data.contrast_resize != "interpolate":
        print("WARNING: the thesis baseline used contrast_resize=interpolate; "
              f"you are using {cfg.data.contrast_resize!r}.")
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    data_root = args.data_root or Path(cfg.data.root)
    run_dir = args.runs_root / cfg.run.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config_resolved.yaml")
    (run_dir / "environment.json").write_text(json.dumps(snapshot(), indent=2), encoding="utf-8")
    set_seed(int(cfg.run.seed), deterministic=bool(cfg.run.deterministic))

    train_df, val_df, test_df = make_splits(load_metadata(data_root), cfg.data)
    result = run_supervised(cfg, train_df, val_df, test_df, data_root / "audio", device, run_dir)
    (run_dir / "metrics.json").write_text(json.dumps({"supervised": result}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
