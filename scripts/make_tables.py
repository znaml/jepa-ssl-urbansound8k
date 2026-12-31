#!/usr/bin/env python
"""Aggregate run outputs into markdown tables."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jepa_ssl.reporting.tables import build_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build results/tables.md from runs/.")
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--baseline", type=Path, default=Path("results/supervised_baseline.json"))
    p.add_argument("--out", type=Path, default=Path("results/tables.md"))
    args = p.parse_args(argv)

    report = build_report(args.runs_root, args.baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
