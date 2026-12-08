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
        if name == "cuda":
            if torch.version.cuda is None:
                raise ValueError("CUDA is unavailable. This Python environment has a PyTorch build without CUDA. "
                                 "On a compatible NVIDIA system, install the CUDA build in the AEGLab environment.")
            raise ValueError(f"CUDA is unavailable. PyTorch was built for CUDA {torch.version.cuda} but cannot "
                             "access an NVIDIA GPU. Check the driver with nvidia-smi in this environment.")
        raise ValueError(f"PyTorch device {name!r} is unavailable in this app process.")
    return torch.device(name)


def execution_device(actual: torch.device) -> dict[str, str | None]:
    """Describe the device holding an executed model's parameters for a study export."""
    label = {"mps": "Apple Metal", "cpu": "CPU"}.get(actual.type)
    if actual.type == "cuda":
        label = torch.cuda.get_device_name(actual)
    return {"device": str(actual), "hardware": label, "torch_version": str(torch.__version__),
            "cuda_build_version": torch.version.cuda}
