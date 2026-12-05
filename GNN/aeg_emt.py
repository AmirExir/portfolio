"""PSCAD single-run ASCII channel exchange and operator-configured native project runs."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

MAX_BYTES = 32 * 1024 * 1024
FILE_LIMIT = 101
ROW = re.compile(r"\s*PGB\(\s*(\d+)\s*\)\s+Output\s+(.*)", re.I)
FIELD = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def read_channels(files: Mapping[str, bytes]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Validate a complete single-run .inf and matching .out blocks; keep source units."""
    if not 2 <= len(files) <= FILE_LIMIT or sum(map(len, files.values())) > MAX_BYTES:
        raise ValueError("Supply one INF and its OUT files, at most 32 MiB in total and 100 blocks.")
    by_name = {name.casefold(): data for name, data in files.items()}
    if len(by_name) != len(files) or any('/' in name or '\\' in name for name in files):
        raise ValueError("Use unique filenames from one output directory.")
    info = [name for name in by_name if name.endswith(".inf")]
    if len(info) != 1:
        raise ValueError("Select exactly one channel-index INF from the run.")
    prefix = info[0][:-4]
    channels = {}
    for line in by_name[info[0]].decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        match = ROW.fullmatch(line)
        if not match:
            raise ValueError("Unrecognized channel-index record. Use a PSCAD ASCII INF.")
        number = int(match[1])
        fields = {k.lower(): value for k, value in FIELD.findall(match[2])}
        if number in channels or "desc" not in fields:
            raise ValueError("Repeated channel number or missing channel description.")
        channels[number] = {"number": number, "description": fields["desc"], "unit": fields.get("units", ""),
                            "group": fields.get("group", ""), "path": fields.get("path", "")}
    if not channels or set(channels) != set(range(1, len(channels) + 1)):
        raise ValueError("Expected contiguous channel numbers starting at PGB(1).")
    groups = (len(channels) + 9) // 10
    blocks = {}
    for name in by_name.keys() - set(info):
        match = re.fullmatch(re.escape(prefix) + r"(?:_(\d+))?\.out", name)
        if not match or (match[1] is None and groups != 1):
            raise ValueError("OUT files must share the INF stem and identify one run.")
        number = int(match[1] or 1)
        if number in blocks:
            raise ValueError("Duplicate channel block.")
        blocks[number] = name
    if set(blocks) != set(range(1, groups + 1)):
        raise ValueError(f"Expected {groups} numbered OUT blocks.")
    columns = {}
    for block, name in sorted(blocks.items()):
        raw = by_name[name].decode("utf-8-sig").strip()
        # Some versions write the project title before the first numeric row.
        first = raw.partition("\n")[0].strip()
        numeric_prefix = re.match(r"^(?:[+.\d-]|nan(?:\s|$)|inf(?:inity)?(?:\s|$))", first, re.I)
        if first and not numeric_prefix and not re.search(r"\d\s+[-+.\d]", first):
            raw = raw.partition("\n")[2]
        try:
            array = np.loadtxt(io.StringIO(raw.replace("D", "E").replace("d", "e")), ndmin=2, comments=None)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric row in {name}.") from exc
        offset = 10 * (block - 1)
        if (array.shape[0] < 2 or array.shape[1] != min(10, len(channels) - offset) + 1
                or not np.isfinite(array).all() or (np.diff(array[:, 0]) <= 0).any()):
            raise ValueError(f"Incorrect channel count, nonfinite samples, or invalid time axis in {name}.")
        if "time_s" in columns and not np.array_equal(columns["time_s"], array[:, 0]):
            raise ValueError("Channel blocks have different sample times.")
        columns["time_s"] = array[:, 0]
        for local in range(1, array.shape[1]):
            number = offset + local
            columns[f"PGB_{number}"] = array[:, local]
    frame = pd.DataFrame(columns)
    meta = {"source": "PSCAD ASCII channel files", "channels": [channels[n] for n in sorted(channels)],
            "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
            "samples": len(frame), "first_time_s": float(frame.time_s.iloc[0]), "last_time_s": float(frame.time_s.iloc[-1])}
    return meta, frame


def project_catalog() -> dict[str, Path]:
    """List only operator-installed study manifests on a configured Windows host."""
    location = os.environ.get("AEGLAB_PSCAD_PROJECTS")
    if os.name != "nt" or not location:
        return {}
    from importlib.util import find_spec
    try:
        available = find_spec("mhi.pscad") is not None
    except ModuleNotFoundError:
        available = False
    if not available:
        return {}
    return {p.parent.name: p for p in sorted(Path(location).glob("*/study.json"))}


def run_project(manifest: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run one trusted self-contained case in a fresh copy and verify new recorded channels."""
    from mhi import pscad
    config = json.loads(manifest.read_text(encoding="utf-8"))
    root = manifest.parent.resolve()
    project = Path(config["project"])
    libraries = [Path(p) for p in config.get("libraries", [])]
    horizon = float(config["end_time_s"])
    output = str(config["output_stem"])
    if (project.suffix.lower() != ".pscx" or any(p.suffix.lower() != ".pslx" for p in libraries)
            or any(p.is_absolute() or '..' in p.parts or not (root / p).is_file() for p in [project, *libraries])
            or not math.isfinite(horizon) or horizon <= 0 or not re.fullmatch(r"[\w .-]+", output)):
        raise ValueError("Invalid PSCAD study manifest. Check relative model paths, output stem and horizon.")
    with TemporaryDirectory(prefix="aeg-emt-") as tmp:
        copy = Path(tmp) / "case"
        def prior_outputs(folder: str, names: list[str]) -> set[str]:
            # Retain input waveforms and resources with other names. Project output
            # stems must be reserved exclusively for new output in the manifest.
            return {name for name in names if
                    (Path(folder, name).is_dir() and re.search(r"\.(?:if|gf)\d", name, re.I))
                    or re.fullmatch(re.escape(output) + r"(?:_\d+)?\.(?:inf|out|psout)", name, re.I)}
        shutil.copytree(root, copy, ignore=prior_outputs)
        case_hash = hashlib.sha256((copy / project).read_bytes()).hexdigest()
        application = pscad.launch(silence=True, load_user_profile=False, version=config.get("pscad_version"))
        if application is None:
            raise RuntimeError("PSCAD could not start. Check the installed version and license.")
        try:
            application.load(*(str(copy / p) for p in [*libraries, project]))
            model = application.project(config.get("project_name", project.stem))
            model.run()
            messages = [{"status": str(m.status), "text": str(m.text)} for m in model.messages()]
            if any(m["status"].lower() in {"error", "fatal"} for m in messages):
                raise RuntimeError("PSCAD reported a load or build error: " + next(
                    m["text"] for m in messages if m["status"].lower() in {"error", "fatal"}))
            # Multiple-run, snapshot and ranked output sets need their own manifest/settings.
            indexes = [p for p in copy.rglob("*.inf") if p.stem.casefold() == output.casefold()]
            if len(indexes) != 1:
                raise RuntimeError("Expected one newly generated matching INF. Configure single-run ASCII channel output.")
            index = indexes[0]
            parts = [index, *[p for p in index.parent.glob("*.out")
                              if re.fullmatch(re.escape(output) + r"(?:_\d+)?\.out", p.name, re.I)]]
            if len(parts) > FILE_LIMIT or sum(p.stat().st_size for p in parts) > MAX_BYTES:
                raise RuntimeError("Generated channel set exceeds the interactive 32 MiB limit.")
            meta, frame = read_channels({p.name: p.read_bytes() for p in parts})
            if not math.isclose(meta["last_time_s"], horizon, rel_tol=1e-7, abs_tol=1e-9):
                raise RuntimeError("The generated channel output did not end at the declared study horizon.")
            meta.update(source="Native PSCAD execution", project=project.name, project_sha256=case_hash,
                        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                        library_sha256={str(p): hashlib.sha256((copy / p).read_bytes()).hexdigest() for p in libraries},
                        automation_version=version("mhi.pscad"), expected_end_time_s=horizon,
                        messages=messages, runtime_messages=model.output(), executed_at_utc=datetime.now(timezone.utc).isoformat())
            return meta, frame
        finally:
            application.quit()
