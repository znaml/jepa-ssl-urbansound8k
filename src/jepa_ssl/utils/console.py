"""Terminal banners and JSON run logging."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

WIDTH = 72


def banner(title: str) -> None:
    print("\n" + "=" * WIDTH)
    print(f"  {title}")
    print("=" * WIDTH)


def section(title: str) -> None:
    print(f"\n{'-' * WIDTH}")
    print(f"  {title}")
    print("-" * WIDTH)


def _to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "item"):  # numpy / torch scalars
        return obj.item()
    return str(obj)


class JSONLogger:
    """Collects one dict per epoch and rewrites the JSON file on every call."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []

    def log(self, row: dict) -> None:
        self.rows.append(dict(row))
        self.path.write_text(json.dumps(self.rows, indent=2, default=_to_jsonable), encoding="utf-8")
