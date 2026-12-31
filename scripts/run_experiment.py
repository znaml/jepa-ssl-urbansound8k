#!/usr/bin/env python
"""Run one or more pipeline stages for a single experiment config."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jepa_ssl.config import load_config
from jepa_ssl.experiments.pipeline import STAGES, resolve_stages, run_pipeline
from jepa_ssl.utils.device import describe_device, get_device


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run SSL / probe / fine-tune stages for one config.")
    p.add_argument("--config", type=Path, required=True, help="Experiment YAML file.")
    p.add_argument("--stages", nargs="+", default=["all"], choices=["all", *STAGES],
                   help="Stages to run. 'all' = cache, ssl, probe, finetune.")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Dot-notation config override, e.g. --set ssl.epochs=2. Repeatable.")
    p.add_argument("--data-root", type=Path, default=None,
                   help="UrbanSound8K root. Defaults to data.root in the config.")
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=None, help="Shortcut for --set run.seed=N.")
    p.add_argument("--force", action="store_true",
                   help="Retrain SSL even if the final checkpoint already exists.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    overrides = list(args.set)
    if args.seed is not None:
        overrides.append(f"run.seed={args.seed}")

    cfg = load_config(args.config, overrides)
    stages = resolve_stages(args.stages)
    device = get_device(args.device)
    data_root = args.data_root or Path(cfg.data.root)

    print(f"Config : {args.config}")
    print(f"Device : {describe_device(device)}")
    print(f"Stages : {', '.join(stages)}")

    run_pipeline(cfg, stages, data_root=data_root, runs_root=args.runs_root,
                 device=device, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
