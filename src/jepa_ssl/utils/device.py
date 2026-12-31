"""Device selection and VRAM reporting."""
from __future__ import annotations

import torch


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cpu":
        torch.set_num_threads(4)
    return device


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device.index or 0)})"
    return "cpu"


def vram_str(device: torch.device) -> str:
    if device.type != "cuda":
        return "n/a (cpu)"
    used = torch.cuda.memory_allocated(device) / 1024**3
    total = torch.cuda.get_device_properties(device).total_memory / 1024**3
    return f"{used:.2f} / {total:.2f} GB"


def clear_vram(device: torch.device) -> None:
    """Release cached-but-unused VRAM blocks between experiment phases."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
