"""PyTorch inference device selection for interactive and command-line GNN screens."""
from __future__ import annotations

import torch


def available_devices() -> dict[str, str]:
    """List detected accelerators first, followed by the always-available CPU."""
    devices = {}
    if torch.cuda.is_available():
        devices["cuda"] = f"NVIDIA CUDA · {torch.cuda.get_device_name(0)}"
    if torch.backends.mps.is_available():
        devices["mps"] = "Apple GPU · Metal (MPS)"
    devices["cpu"] = "CPU"
    return devices


def checked_device(name: str) -> torch.device:
    """Resolve a requested PyTorch backend, rejecting unavailable devices."""
    if name not in available_devices():
        raise ValueError(f"PyTorch device {name!r} is unavailable in this app process.")
    return torch.device(name)
