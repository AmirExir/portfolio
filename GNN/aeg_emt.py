"""PSCAD single-run ASCII channel exchange and operator-configured native project runs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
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
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .aeg_model_set import ModelSet
    from .aeg_pscad_file import ProjectDocument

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
    root = Path(location).resolve()
    return {p.parent.name: p for p in sorted(root.glob("*/study.json"))
            if p.is_file() and p.resolve().is_relative_to(p.parent.resolve()) and p.parent.resolve().parent == root}


@dataclass(frozen=True)
class _Study:
    root: Path
    project: Path
    libraries: list[Path]
    output: str
    horizon: float
    name: str
    pscad_version: str | None
    digest: str


def _read_study(manifest: Path) -> _Study:
    root = manifest.parent.resolve()
    if not manifest.resolve().is_relative_to(root):
        raise ValueError("The manifest resolves outside its project directory.")
    raw = manifest.read_bytes()
    try:
        config = json.loads(raw)
        project = Path(config["project"])
        libraries = [Path(p) for p in config.get("libraries", [])]
        horizon = float(config["end_time_s"])
        output = config["output_stem"]
        name = config.get("project_name", project.stem)
        if (project.suffix.lower() != ".pscx" or any(p.suffix.lower() != ".pslx" for p in libraries)
                or any(p.anchor or ".." in p.parts or not (root / p).resolve().is_relative_to(root)
                       or not (root / p).is_file() for p in [project, *libraries])
                or isinstance(config["end_time_s"], bool) or not math.isfinite(horizon) or horizon <= 0
                or not re.fullmatch(r"[\w .-]+", output) or not isinstance(name, str) or not name):
            raise ValueError("Invalid path, output stem, project name or horizon.")
        return _Study(root, project, libraries, output, horizon, name, config.get("pscad_version"),
                      hashlib.sha256(raw).hexdigest())
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid PSCAD study manifest. Check relative model paths, output stem and horizon.") from exc


def _matches(study: _Study, document: ProjectDocument) -> bool:
    p = study.root / study.project
    return (document.filename == study.project.name and document.name == study.project.stem == study.name
            and p.stat().st_size == len(document.source) and p.read_bytes() == document.source)


def _library_match(study: _Study, expected: dict[str, str] | None, folder: Path) -> bool:
    if expected is None:
        return True
    actual = {p.name.casefold(): hashlib.sha256((folder / p).read_bytes()).hexdigest() for p in study.libraries}
    return len(actual) == len(study.libraries) and actual == expected


@dataclass(frozen=True)
class NativeProjectInputs:
    """Identities of one registered project's source, execution settings and ordered libraries."""
    manifest_sha256: str
    project_sha256: str
    libraries: tuple[tuple[str, str], ...]

    def matches_report(self, report: dict) -> bool:
        """Check whether the displayed execution used the current registered inputs."""
        return (report.get("manifest_sha256") == self.manifest_sha256
                and report.get("source_project_sha256") == self.project_sha256
                and list(report.get("library_sha256", {}).items()) == list(self.libraries))


def project_run_inputs(manifest: Path, group: ModelSet | None = None) -> NativeProjectInputs:
    """Resolve the selected project's own approved dependency order and verify attached library bytes."""
    verify_pscad_assets(group)
    study = _read_study(manifest)
    libraries = tuple((str(p), hashlib.sha256((study.root / p).read_bytes()).hexdigest()) for p in study.libraries)
    required = {Path(p).name.casefold(): h for p, h in libraries}
    if len(required) != len(libraries):
        raise ValueError("The project manifest contains ambiguous library filenames.")
    if group is not None and (group.names(".pswx") or group.names(".pslx")):
        attached = {n.casefold(): group.projects[n] for n in group.names(".pslx")}
        # A PSWX may declare other projects' libraries. They are outside this run.
        declared = {r["filename"].casefold() for r in group.references if r["role"] == "library"}
        unexpected = attached.keys() - required.keys() - declared
        if unexpected:
            raise ValueError("Library outside the selected project or workspace: " + ", ".join(sorted(unexpected)))
        for name, digest in required.items():
            if name not in attached:
                raise ValueError(f"Attach the required library {name} for this registered project.")
            if attached[name].edits:
                raise ValueError(f"Save and register the edited library {name} before running.")
            if attached[name].digest != digest:
                raise ValueError(f"The attached {name} differs from the registered project library.")
    return NativeProjectInputs(study.digest, hashlib.sha256((study.root / study.project).read_bytes()).hexdigest(), libraries)


def verify_pscad_assets(group: ModelSet | None) -> None:
    """Reject a native run whose uploaded external model dependencies are inventory-only."""
    if group is None:
        return
    from .aeg_model_set import PSCAD_EXTERNAL_ROLES
    external = [r["filename"] for r in group.records if Path(r["filename"]).suffix.lower() in PSCAD_EXTERNAL_ROLES]
    if external:
        raise ValueError("External model assets require dependency and build validation on the native PSCAD host. "
                         "This file set supports inventory and recorded waveforms. Attached assets: " + ", ".join(external))


def matching_project_catalog(document: ProjectDocument, library_hashes: dict[str, str] | None = None) -> dict[str, Path]:
    """List installed runnable manifests with exactly the uploaded filename, namespace and source bytes."""
    matches = {}
    for name, path in project_catalog().items():
        try:
            study = _read_study(path)
            if _matches(study, document) and _library_match(study, library_hashes, study.root):
                matches[name] = path
        except (OSError, ValueError, RuntimeError):
            # Incomplete or dangling operator entries cannot authorize a document.
            continue
    return matches


def _stage_document(path: Path, document: ProjectDocument) -> None:
    """Validate numeric overrides from the source model, write private copy, and verify all schematic data."""
    from mhi.xml.pscad import ProjectFile
    from .aeg_pscad_file import NUMBER, open_project

    original = path.read_bytes()
    if original != document.source or path.name != document.filename:
        raise ValueError("The staged source differs from the open PSCAD document.")
    verified = open_project(path.name, original)
    if verified.name != document.name or verified.name != path.stem or verified.sheets != document.sheets:
        raise ValueError("The installed PSCAD namespace or schematic IDs differ from the document.")
    if not document.edits:
        return
    project = ProjectFile(path)
    for key, literal in document.edits.items():
        token = NUMBER.fullmatch(literal) if isinstance(literal, str) else None
        if token is None or not isinstance(key, tuple) or len(key) != 3:
            raise ValueError("Invalid PSCAD numeric edit.")
        sheet, uid, parameter = key
        if sheet not in verified.sheets:
            raise ValueError("Unknown PSCAD schematic for staged edit.")
        verified.change(sheet, uid, parameter, token[2])
        if verified.edits.get(key) != literal:
            raise ValueError("PSCAD edit must preserve the source parameter unit and identity.")
        project.definition[sheet].schematic.find_by_id(uid, raise_if_not_found=True)[parameter] = literal
    project.save_as(path)
    restored = open_project(path.name, path.read_bytes())
    expected = verified.sheets
    for sheet, rows in expected.items():
        for row in rows:
            for key in row["parameters"]:
                row["parameters"][key] = verified.edits.get((sheet, row["id"], key), row["parameters"][key])
    if restored.name != document.name or restored.sheets != expected:
        raise ValueError("The staged PSCAD project changed a schematic ID, parameter or connection.")


def run_project(manifest: Path, *, document: ProjectDocument | None = None, expected_libraries: dict[str, str] | None = None,
                inputs: NativeProjectInputs | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run a configured copy, optionally using numeric edits to its byte-identical approved source."""
    if document is not None and manifest.resolve() not in {p.resolve() for p in project_catalog().values()}:
        raise ValueError("The PSCAD document requires an operator-installed project manifest.")
    study = _read_study(manifest)
    if inputs is not None and study.digest != inputs.manifest_sha256:
        raise ValueError("Registered PSCAD run settings changed. Review the current selection and run again.")
    if document is not None and not _matches(study, document):
        raise ValueError("The installed PSCAD filename, namespace or source bytes differ from the open project.")
    project, libraries, output, horizon, root = study.project, study.libraries, study.output, study.horizon, study.root
    with TemporaryDirectory(prefix="aeg-emt-") as tmp:
        copy = Path(tmp) / "case"
        def prior_outputs(folder: str, names: list[str]) -> set[str]:
            # Retain input waveforms and resources with other names. Project output
            # stems must be reserved exclusively for new output in the manifest.
            for name in names:
                child = Path(folder, name)
                if not child.resolve().is_relative_to(root) or (child.is_dir() and child.resolve() != child):
                    raise ValueError("The project includes an external resource or linked directory.")
            return {name for name in names if
                    (Path(folder, name).is_dir() and re.search(r"\.(?:if|gf)\d", name, re.I))
                    or re.fullmatch(re.escape(output) + r"(?:_\d+)?\.(?:inf|out|psout)", name, re.I)}
        shutil.copytree(root, copy, ignore=prior_outputs)
        original_hash = hashlib.sha256((copy / project).read_bytes()).hexdigest()
        if inputs is not None and original_hash != inputs.project_sha256:
            raise ValueError("The staged PSCAD source differs from the selected project.")
        if document is not None:
            _stage_document(copy / project, document)
        case_hash = hashlib.sha256((copy / project).read_bytes()).hexdigest()
        if not _library_match(study, expected_libraries, copy):
            raise ValueError("The staged PSCAD libraries differ from the attached library set.")
        library_hashes = {str(p): hashlib.sha256((copy / p).read_bytes()).hexdigest() for p in libraries}
        if inputs is not None and tuple(library_hashes.items()) != inputs.libraries:
            raise ValueError("The staged PSCAD libraries differ from the selected project.")
        from mhi import pscad
        application = pscad.launch(silence=True, load_user_profile=False, version=study.pscad_version)
        if application is None:
            raise RuntimeError("PSCAD could not start. Check the installed version and license.")
        try:
            application.load(*(str(copy / p) for p in [*libraries, project]))
            model = application.project(study.name)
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
                        source_project_sha256=original_hash, manifest_sha256=study.digest, library_sha256=library_hashes,
                        parameter_edits=[{"sheet": sheet, "component_id": uid, "parameter": key, "value": value}
                                         for (sheet, uid, key), value in (document.edits.items() if document else [])],
                        automation_version=version("mhi.pscad"), expected_end_time_s=horizon,
                        messages=messages, runtime_messages=model.output(), executed_at_utc=datetime.now(timezone.utc).isoformat())
            return meta, frame
        finally:
            application.quit()
