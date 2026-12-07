"""Isolated ANDES study runner shared by the Streamlit and native desktops."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def andes_python() -> str | None:
    """Resolve the operator-configured interpreter or the installed ANDES environment."""
    executable = os.getenv("AEGLAB_ANDES_PYTHON")
    if executable:
        # Keep the venv interpreter path, even when its executable is a symlink.
        path = Path(executable).expanduser().absolute()
        return str(path) if path.is_file() and os.access(path, os.X_OK) else None
    return sys.executable if find_spec("andes") else None


def checked_trace(report: dict, data: bytes) -> pd.DataFrame:
    """Verify source digest, sample count and finite declared channels before plotting."""
    if hashlib.sha256(data).hexdigest() != report.get("trace_csv_sha256"):
        raise ValueError("The voltage trajectory checksum does not match the study report.")
    trace = pd.read_csv(io.BytesIO(data))
    expected = {f"bus_{bus['bus_id']}_vm_pu" for bus in report["initial_ac"]["buses"]}
    expected.update(report.get("state_channels", {}))
    expected.add("time_s")
    if len(trace) != report["simulation"]["number_of_samples"] or not expected.issubset(trace.columns):
        raise ValueError("The trajectory does not match the reported sample or channel inventory.")
    if not np.isfinite(trace.loc[:, sorted(expected)].to_numpy(dtype=float)).all():
        raise ValueError("The trajectory contains a nonfinite channel value.")
    return trace


def live_stability(
    pair: tuple[bytes, bytes] | None = None,
    *,
    bus: int = 5,
    duration: float = 0.1,
    start_s: float = 1.0,
    stop_s: float = 12.0,
    rf_pu: float = 0.0,
    xf_pu: float = 1e-4,
) -> tuple[dict, bytes]:
    """Execute the configured ANDES worker in a fresh study directory with bounded runtime."""
    executable = andes_python()
    if executable is None:
        raise ValueError("Live stability needs the ANDES environment configured on this server.")
    if pair is not None and any(not 0 < len(data) <= 8 * 1024**2 for data in pair):
        raise ValueError("Use a nonempty RAW and DYR file, each up to 8 MiB.")
    with TemporaryDirectory(prefix="aeg-andes-") as temp:
        work = Path(temp)
        report_path, trace_path = work / "report.json", work / "trace.csv"
        name = "GNN.dynamic_benchmark" if pair is None else "GNN.aeg_dynamic_case"
        args = [
            executable,
            "-m",
            name,
            "--report",
            str(report_path),
            "--trace",
            str(trace_path),
            "--include-states",
        ]
        if pair is not None:
            raw, dyr = work / "input.raw", work / "input.dyr"
            raw.write_bytes(pair[0])
            dyr.write_bytes(pair[1])
            args.extend(
                [
                    "--raw",
                    str(raw),
                    "--dyr",
                    str(dyr),
                    "--bus",
                    str(bus),
                    "--duration",
                    str(duration),
                    "--start",
                    str(start_s),
                    "--stop",
                    str(stop_s),
                    "--rf",
                    str(rf_pu),
                    "--xf",
                    str(xf_pu),
                ]
            )
        pycode = os.getenv("AEGLAB_ANDES_PYCODE")
        if pycode:
            args.extend(["--pycode-dir", str(Path(pycode).resolve())])
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "MPLCONFIGDIR": str(work / "matplotlib"),
        }
        try:
            run = subprocess.run(
                args, cwd=work, env=env, capture_output=True, text=True, timeout=240, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(
                "ANDES could not finish on this host within the four-minute study window."
            ) from exc
        if run.returncode:
            lines = (run.stderr or run.stdout).strip().splitlines()
            detail = lines[-1][:500] if lines else f"exit code {run.returncode}"
            raise ValueError(f"ANDES study failed. {detail}")
        report, data = json.loads(report_path.read_text(encoding="utf-8")), trace_path.read_bytes()
        checked_trace(report, data)
        return report, data
