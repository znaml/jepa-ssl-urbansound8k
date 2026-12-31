"""Build markdown result tables from runs/*/metrics.json and the supervised baseline."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"


def build_report(runs_root: str | Path, baseline_path: str | Path) -> str:
    runs_root = Path(runs_root)
    baseline = _load(Path(baseline_path))
    base_f1 = baseline.get("test_f1")

    lines = ["# Results", ""]
    if base_f1 is not None:
        lines += [f"Supervised baseline test macro F1: **{base_f1:.4f}** "
                  f"(val {baseline.get('val_f1', float('nan')):.4f}).", ""]

    lines += ["## Main results", "",
              "| Run | Probe val F1 | Probe test F1 | FT val F1 | FT test F1 | FT Δ vs baseline |",
              "|---|---|---|---|---|---|"]
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        m = _load(run_dir / "metrics.json")
        if not m or ("probe" not in m and "finetune" not in m):
            continue
        probe, ft = m.get("probe", {}), m.get("finetune", {})
        delta = ""
        if base_f1 is not None and isinstance(ft.get("test_f1"), (int, float)):
            delta = f"{ft['test_f1'] - base_f1:+.4f}"
        lines.append(
            f"| {run_dir.name} | {_fmt(probe.get('best_val_f1'))} | {_fmt(probe.get('test_f1'))} "
            f"| {_fmt(ft.get('best_val_f1'))} | {_fmt(ft.get('test_f1'))} | {delta or 'n/a'} |"
        )

    mat_csv = next(runs_root.glob("*/maturation/maturation.csv"), None)
    if mat_csv is not None:
        df = pd.read_csv(mat_csv)
        lines += ["", f"## Representation maturation (source: `{mat_csv.parent.parent.name}`)", ""]
        lines.append("| SSL epoch | LP val F1 | LP test F1 |")
        lines.append("|---|---|---|")
        for _, r in df.iterrows():
            if r.get("status") == "ok":
                lines.append(f"| {int(r.ssl_epoch)} | {r.lp_val_f1:.4f} | {r.lp_test_f1:.4f} |")

    lines.append("")
    return "\n".join(lines)
