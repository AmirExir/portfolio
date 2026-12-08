"""Install the AEGLab desktop and browser into a dedicated Windows environment."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import sysconfig
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
WHEELS = {"cuda": "cu128", "cpu": "cpu"}
WHEEL_INDEX = "https://download.pytorch.org/whl"


def install(project: Path, device: str) -> None:
    """Install the selected PyTorch build and verify AEGLab on that device."""
    wheel = WHEELS[device]
    requires = project / "requirements.txt"
    torch_pin = re.search(r"^torch==(\d+\.\d+\.\d+)$", requires.read_text(encoding="utf-8"), re.MULTILINE)
    if not torch_pin:
        raise ValueError("GNN/requirements.txt must specify an exact PyTorch version.")

    env_dir = project / ".venv-windows"
    if env_dir.exists() and not (env_dir / "pyvenv.cfg").is_file():
        raise ValueError(f"Choose a fresh AEGLab folder. {env_dir} already exists without a virtual environment.")
    python = env_dir / "Scripts" / "python.exe"
    print(f"Installing the {wheel} build of PyTorch {torch_pin[1]} in {env_dir}", flush=True)
    subprocess.run([sys.executable, "-m", "venv", env_dir], check=True)
    pip = [python, "-m", "pip"]
    # A local version suffix lets pip switch an existing environment between CPU and CUDA.
    subprocess.run([*pip, "install", "--index-url", f"{WHEEL_INDEX}/{wheel}",
                    f"torch=={torch_pin[1]}+{wheel}"], check=True)
    subprocess.run([*pip, "install", "-r", requires], check=True)
    subprocess.run([*pip, "check"], check=True)
    subprocess.run([python, project / "aeg_tk.py", "--help"], check=True)
    subprocess.run([python, "-m", "GNN.gnn_runtime_check", "--device", device], cwd=project.parent, check=True)


def main() -> int:
    """Set up the x64 Windows build using CPython's launcher or a matching interpreter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=WHEELS, nargs="?")
    args = parser.parse_args()
    if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12)
            or sysconfig.get_platform() != "win-amd64"):
        parser.exit(1, "Use 64-bit x86 CPython 3.12 for Windows with Tcl/Tk installed.\n")
    try:
        import tkinter as tk
    except ImportError as exc:
        parser.exit(1, f"Enable Tcl/Tk in the Python 3.12 installer and rerun setup. {exc}\n")
    try:
        root = tk.Tk()
        root.withdraw()
        root.destroy()
    except tk.TclError as exc:
        parser.exit(1, f"Open setup in a Windows desktop session with working Tcl/Tk. {exc}\n")
    device = args.device
    if device is None:
        device = input("Enter cuda for a compatible NVIDIA GPU, or cpu for a CPU installation: ").strip().lower()
        if device not in WHEELS:
            parser.exit(2, "Run setup again and choose cuda or cpu.\n")
    try:
        install(PROJECT, device)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"AEGLab setup stopped: {exc}", file=sys.stderr)
        return 1
    print("Ready. Open AEGLab Desktop.cmd or Open AEGLab Browser.cmd.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
