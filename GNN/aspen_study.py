"""Read ordered ASPEN study bundles and dispatch a private, isolated native fault job."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .aspen_case import AspenCase, inspect_olx
from .case_exchange import MAX_UPLOAD
from .aspen_fault import FaultSpec
from .aspen_flt import read_flt

BASES = {".olr", ".olx"}
ROLES = {".olr": "Native base network", ".olx": "Full XML base network",
         ".adx": "XML network changes", ".chf": "Text network changes",
         ".adr": "Unidentified companion · retained only", ".flt": "Fault specification"}


@dataclass(frozen=True)
class AspenDocument:
    """Original case bytes, ordered companions, and optional portable inventory."""
    filename: str
    files: dict[str, bytes]
    inventory: AspenCase | None
    manifest: tuple[dict, ...]
    digest: str
    faults: tuple[tuple[str, FaultSpec], ...] = ()

    @property
    def edits(self) -> dict:
        """Native case edits are represented by separate, ordered change files."""
        return {}

    @property
    def has_unidentified(self) -> bool:
        """The role of an ADR must be established before the bundle can be studied."""
        return any(Path(name).suffix.lower() == ".adr" for name in self.files)


def open_aspen(files: dict[str, bytes], primary: str) -> AspenDocument:
    """Inspect one OLR or OLX and preserve the exact ordered companion sequence."""
    if primary not in files or Path(primary).suffix.lower() not in BASES:
        raise ValueError("Select a base OLR or full OLX and attach its change files in application order.")
    if any(not isinstance(data, bytes) or not data for data in files.values()):
        raise ValueError("Each ASPEN project member must contain file bytes.")
    if len(files) > 16 or sum(map(len, files.values())) > MAX_UPLOAD:
        raise ValueError("Choose up to 16 ASPEN files totaling at most 32 MiB.")
    names, manifest = set(), []
    ordered = {primary: files[primary], **files}
    for name, data in ordered.items():
        suffix = Path(name).suffix.lower()
        if not name or any(c in name for c in ("/", "\\", ":", "\x00")) or name.casefold() in names:
            raise ValueError("ASPEN uploads need distinct filenames without directory paths.")
        if suffix not in ROLES or (name != primary and suffix in BASES):
            raise ValueError("Choose one nonempty OLR/OLX and matching fault definitions or ordered change files.")
        names.add(name.casefold())
        manifest.append({"order": len(manifest), "file": name, "role": ROLES[suffix], "bytes": len(data),
                         "sha256": sha256(data).hexdigest()})
    inventory = inspect_olx(ordered[primary]) if Path(primary).suffix.lower() == ".olx" else None
    digest = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    fault_files = [name for name in files if Path(name).suffix.lower() == ".flt"]
    faults = ()
    if fault_files:
        if inventory is None or len(fault_files) != 1 or len(ordered) != 2:
            raise ValueError("Open one full OLX and one FLT together. Apply native network changes before exporting the OLX.")
        faults = read_flt(ordered[fault_files[0]], inventory)
    return AspenDocument(primary, ordered, inventory, tuple(manifest), digest, faults)


def native_python() -> Path | None:
    """Return the explicitly configured local licensed Windows Python, when available."""
    value = os.getenv("AEGLAB_ASPEN_PYTHON", "")
    exe = Path(value)
    return exe if os.name == "nt" and exe.is_absolute() and exe.is_file() else None


def native_study(doc: AspenDocument, action: str, fault: dict | None = None) -> tuple[dict, bytes | None]:
    """Spawn the isolated native process on a temporary copy, preserving originals and change order."""
    if doc.faults:
        raise ValueError("Use the portable FLT event controls or the original fault file in native OneLiner.")
    if doc.has_unidentified:
        raise ValueError("ADR purpose is unresolved. Reopen the study with verified network change files.")
    python = native_python()
    if python is None:
        raise ValueError("Configure a licensed Windows host with AEGLAB_ASPEN_PYTHON.")
    if action not in ("inspect", "fault"):
        raise ValueError("Invalid OneLiner request.")
    worker = Path(__file__).resolve().with_name("aspen_native.py")
    with TemporaryDirectory(prefix="aeg-aspen-") as tmp:
        folder = Path(tmp)
        names = []
        for i, (name, content) in enumerate(doc.files.items()):
            stage = f"input_{i}{Path(name).suffix.lower()}"
            (folder / stage).write_bytes(content)
            names.append(stage)
        job = dict(fault or {}, action=action, base=names[0], changes=names[1:])
        (folder / "request.json").write_text(json.dumps(job, allow_nan=False), encoding="utf-8")
        # Vendor diagnostic logs may use %TEMP%. Keep each run and its logs together.
        try:
            proc = subprocess.run([str(python), str(worker)], cwd=folder, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
                                  env=dict(os.environ, TEMP=tmp, TMP=tmp), check=False)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("OneLiner timed out after 180 seconds.") from exc
        if proc.returncode:
            err = folder / "error.txt"
            detail = err.read_text(encoding="utf-8")[:2000] if err.exists() else f"exit code {proc.returncode}"
            raise ValueError(f"OneLiner did not complete the study. {detail}")
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        result.update(inputs=doc.manifest, runner_sha256=sha256(worker.read_bytes()).hexdigest())
        if action == "fault":
            return result, None
        export = folder / "working.olx"
        if not export.is_file() or not 0 < export.stat().st_size <= MAX_UPLOAD:
            raise ValueError("The native working export is absent, empty, or exceeds 32 MiB.")
        return result, export.read_bytes()
