"""Load an operator-installed PSS/E 35 dynamics package in a fresh private Windows worker."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from psse_validate_case import PSSEError, _checked


def _profile(path: Path) -> dict:
    """Validate a locally administered single-directory native load profile."""
    profile = json.loads(path.read_bytes())
    if not isinstance(profile, dict):
        raise ValueError("Expected a native PSS®E profile object.")
    base, dyr, libraries = profile.get("base"), profile.get("dynamics"), profile.get("libraries", [])
    if not isinstance(libraries, list) or not isinstance(base, str) or not isinstance(dyr, str):
        raise ValueError("Specify base, dynamics and ordered libraries in the PSS®E profile.")
    files = [base, dyr, *libraries]
    if any(not isinstance(n, str) or not n or re.search(r"[/\\:\x00-\x1f]", n) for n in files):
        raise ValueError("Use plain filenames within the installed project.")
    if (len({n.casefold() for n in files}) != len(files) or Path(base).suffix.lower() not in {".raw", ".sav"}
            or Path(dyr).suffix.lower() != ".dyr" or any(Path(n).suffix.lower() != ".dll" for n in libraries)
            or not re.fullmatch(r"35\.\d+\.\d+", str(profile.get("version", "")))
            or type(profile.get("bus_capacity")) is not int or profile["bus_capacity"] <= 0):
        raise ValueError("Expected a versioned PSS®E 35 RAW/SAV + DYR profile with a positive bus capacity.")
    hashes = profile.get("sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(files) or any(
            not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()):
        raise ValueError("The native profile must pin every approved input by SHA-256.")
    return profile


def matching_profiles(records: list[dict]) -> dict[str, Path]:
    """Offer only configured Windows profiles whose exact named original set was selected."""
    root = os.getenv("AEGLAB_PSSE_PROJECTS")
    python = os.getenv("AEGLAB_PSSE_PYTHON")
    if os.name != "nt" or not root or not python or not Path(python).is_file():
        return {}
    hashes = {row["filename"]: row["sha256"] for row in records}
    return {p.parent.name: p for p in Path(root).resolve().glob("*/study.json")
            if p.resolve().is_relative_to(Path(root).resolve()) and _profile(p)["sha256"] == hashes}


def load_installed(api: Any, profile_path: Path, temp: Path, expected: dict[str, str]) -> dict:
    """Verify staged bytes, engine version and every native API status before reporting a load."""
    p = _profile(profile_path)
    if p["sha256"] != expected:
        raise ValueError("The installed profile does not match the selected files.")
    for name, digest in expected.items():
        original = (profile_path.parent / name).resolve()
        if original.parent != profile_path.parent.resolve():
            raise ValueError("Native project file resolves outside its configured directory.")
        raw = original.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Installed file checksum mismatch for {name}.")
        (temp / name).write_bytes(raw)
    completed = []
    _checked(api, "psseinit", p["bus_capacity"])
    try:
        actual = api.psseversion()
        if not isinstance(actual, (tuple, list)) or len(actual) != 6 or ".".join(map(str, actual[1:4])) != p["version"]:
            raise PSSEError("Native PSS®E version does not match the installed profile.")
        base = str(temp / p["base"])
        if base.lower().endswith(".raw"):
            _checked(api, "read", 0, base)
        else:
            _checked(api, "case", base)
        completed.append(p["base"])
        for dll in p.get("libraries", []):
            _checked(api, "addmodellibrary", str(temp / dll))
            completed.append(dll)
        _checked(api, "dyre_new", [1, 1, 1, 1], str(temp / p["dynamics"]), "", "", "")
        completed.append(p["dynamics"])
        return {"operation": "PSS/E dynamics file load", "engine_version": p["version"], "loaded_in_order": completed,
                "sha256": expected, "profile_sha256": sha256(profile_path.read_bytes()).hexdigest(),
                "created_utc": datetime.now(timezone.utc).isoformat(), "time_simulation_performed": False}
    finally:
        _checked(api, "pssehalt_2")


def native_preflight(profile: Path, records: list[dict]) -> dict:
    """Run a configured worker with hashes only; executable bytes are sourced from the installed package."""
    if profile not in matching_profiles(records).values():
        raise ValueError("No matching registered Windows PSS®E profile.")
    with TemporaryDirectory(prefix="aeg-psse-") as folder:
        work = Path(folder)
        (work / "selection.json").write_text(json.dumps({r["filename"]: r["sha256"] for r in records}), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]), os.getenv("PYTHONPATH", "")]))
        try:
            run = subprocess.run([os.environ["AEGLAB_PSSE_PYTHON"], "-m", "GNN.aeg_psse_native", str(profile.resolve())],
                                 cwd=work, env=env, capture_output=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("The PSS®E load exceeded three minutes.") from exc
        if run.returncode:
            tail = run.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["No diagnostics"]
            raise RuntimeError("PSS®E file load failed. " + tail[0][:400])
        return json.loads((work / "report.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    if os.name != "nt":
        sys.exit("Native PSS/E requires a configured Windows installation.")
    importlib.import_module("psse35")
    result = load_installed(importlib.import_module("psspy"), Path(sys.argv[1]), Path.cwd(),
                            json.loads(Path("selection.json").read_text(encoding="utf-8")))
    Path("report.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
