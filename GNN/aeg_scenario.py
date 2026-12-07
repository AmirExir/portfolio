"""Save and restore working scenarios against a verified source-case fingerprint."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json

from .aeg_case import AegCase
from .aeg_parameters import parameter_overrides
from .aeg_studies import StudyLimits
from .aeg_workspace import Workspace

LEGACY_FORMAT = "aeglab-switching-v1"
SETPOINT_FORMAT = "aeglab-scenario-v2"
FORMAT = "aeglab-scenario-v3"


def save_scenario(ws: Workspace) -> bytes:
    """Serialize input assumptions, switching edits and the source identity."""
    return json.dumps({"format": FORMAT, "saved_utc": datetime.now(timezone.utc).isoformat(),
                       "case": ws.case.name, "source_sha256": ws.case.source_sha256,
                       "edits": ws.edits, "parameters": ws.parameters, "names": ws.names, "criteria": asdict(ws.limits)}, indent=2, allow_nan=False).encode()


def _read_json(data: bytes) -> dict:
    def unique(items: list) -> dict:
        mapping = dict(items)
        if len(mapping) != len(items):
            raise ValueError("Duplicate field in saved file.")
        return mapping
    try:
        return json.loads(data, object_pairs_hook=unique)
    except (RecursionError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid saved JSON.") from exc


def open_scenario(case: AegCase, data: bytes) -> Workspace:
    """Validate the entire overlay before creating a new working copy of the loaded case."""
    if not 0 < len(data) <= 4 * 1024**2:
        raise ValueError("Supply a nonempty scenario up to 4 MiB.")
    record = _read_json(data)
    if not isinstance(record, dict) or record.get("format") not in (LEGACY_FORMAT, SETPOINT_FORMAT, FORMAT):
        raise ValueError("Unrecognized AEGLab scenario format.")
    if record.get("source_sha256") != case.source_sha256:
        raise ValueError("Source fingerprint mismatch. Load the original case for this scenario.")
    criteria = record.get("criteria")
    if not isinstance(criteria, dict) or criteria.keys() != asdict(StudyLimits()).keys():
        raise ValueError("The saved scenario must specify every assessment criterion.")
    limits = StudyLimits(**criteria)
    edits = record.get("edits")
    if not isinstance(edits, dict) or not edits.keys() <= set(case.equipment.equipment_id):
        raise ValueError("Scenario contains an unrecognized equipment ID or edit table.")
    if any(type(value) is not bool for value in edits.values()):
        raise ValueError("All scenario edits must be boolean.")
    parameters = record.get("parameters", {} if record["format"] == LEGACY_FORMAT else None)
    if not isinstance(parameters, dict):
        raise ValueError("Expected an equipment setpoint table in the scenario.")
    names = record.get("names", {} if record["format"] != FORMAT else None)
    if not isinstance(names, dict):
        raise ValueError("Expected a working equipment name table in the scenario.")
    ws = Workspace(case)
    for uid, name in names.items():
        label = ws.name_override(uid, name)
        if label is not None:
            ws.names[uid] = label
    validated = {}
    for uid, fields in parameters.items():
        # Build only the final record; restoring large overlays must not create undo snapshots.
        item = ws._item(uid)
        changes = parameter_overrides(case.net, item, fields)
        if changes:
            validated[uid] = changes
    ws.parameters = validated
    ws.edits = dict(edits)
    ws.limits = limits
    return ws


def scenario_controls(ws: Workspace) -> None:
    """Provide reusable private scenario overlays alongside electrical result downloads."""
    import streamlit as st
    with st.expander("Save or reopen a working scenario"):
        st.caption("Save the equipment changes and study criteria. Restore against the same source file or public case.")
        st.download_button("Save scenario JSON", save_scenario(ws), file_name="aeglab-scenario.json",
                           mime="application/json", key="aeg_scenario_save")
        file = st.file_uploader("Saved scenario JSON", type=["json"], key="aeg_scenario_load")
        if file is not None and st.button("Replace working scenario"):
            try:
                restored = open_scenario(ws.case, file.getvalue())
            except (ValueError, TypeError, RecursionError) as exc:
                st.error(f"Could not restore scenario. {exc}")
                return
            st.session_state.aeg_workspace = restored
            st.rerun()
