"""Layered YAML configuration with dotted CLI overrides and validation."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


class Config(dict):
    """A dict with attribute access, e.g. ``cfg.model.mask_ratio``."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read(path: Path) -> dict:
    """Read a YAML file and resolve its ``_base_`` parent recursively (no validation)."""
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    parent = raw.pop("_base_", None)
    if parent is not None:
        raw = _deep_merge(_read(path.parent / parent), raw)
    return raw


def _set_dotted(tree: dict, dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = tree
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def validate(raw: dict) -> None:
    """Fail fast on configs that would silently produce wrong experiments."""
    model, data = raw["model"], raw["data"]
    if model["init"] not in {"pretrained", "random"}:
        raise ValueError(f"model.init must be 'pretrained' or 'random', got {model['init']!r}")
    if not 0.0 < float(model["mask_ratio"]) < 1.0:
        raise ValueError(f"model.mask_ratio must be in (0, 1), got {model['mask_ratio']}")
    train = set(data["train_folds"])
    if train & {data["val_fold"], data["test_fold"]} or data["val_fold"] == data["test_fold"]:
        raise ValueError("train, val and test folds overlap; check data.* fold settings")


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    """Load an experiment config, apply ``KEY=VALUE`` overrides, then validate."""
    raw = _read(Path(path))
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like KEY=VALUE, got {item!r}")
        _set_dotted(raw, key.strip(), yaml.safe_load(value))
    validate(raw)
    return Config(raw)


def to_plain(obj: Any) -> Any:
    """Recursively convert Config objects to plain dicts for YAML/JSON output."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain(v) for v in obj]
    return obj


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(to_plain(cfg), fh, sort_keys=False)
