"""Study-file inventory and execution surfaces for explicitly selected native models."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .aeg_model_set import ModelSet, open_model_set, PSCAD_ROLES, PSSE_ROLES, checked_files, SET_LIMIT
from .aeg_case import AegCase


def _psse_models(group: ModelSet) -> None:
    from .aeg_specialist import _pair, warn_original_study
    from .aeg_psse_native import matching_profiles, native_preflight
    if group.models:
        counts = Counter(r["model"] for r in group.models)
        with st.expander(f"Dynamics inventory · {len(group.models):,} records · {len(counts)} model types", expanded=True):
            st.caption(" · ".join(f"{model} × {count}" for model, count in counts.most_common(20)))
            st.dataframe(pd.DataFrame(group.models), hide_index=True, use_container_width=True)
    if group.names(".dyr"):
        with st.expander("Run RAW + DYR stability", expanded=True):
            try:
                _pair(group)
            except (ValueError, OSError, RuntimeError) as exc:
                st.warning(f"ANDES study unavailable. {exc}")
    if group.names(".dll") or group.names(".sav") or group.names(".dyr") or group.names(".snp"):
        try:
            profiles = matching_profiles(group.records)
        except (ValueError, OSError) as exc:
            st.error(f"Invalid local PSS®E project configuration. {exc}")
            return
        if profiles:
            choice = st.selectbox("Registered PSS®E 35 project", list(profiles))
            try:
                profile_hash = sha256(profiles[choice].read_bytes()).hexdigest()
            except OSError as exc:
                st.error(f"Could not read the selected PSS®E profile. {exc}")
                return
            scope = (group.identity, choice, profile_hash)
            warn_original_study({r["sha256"] for r in group.records if r["role"] in {"Power-flow case", "Native saved case"}})
            st.caption("PSS®E loads the original base, then DLLs in the registered profile order, then the DYR.")
            if st.button("Load case and dynamics in PSS®E"):
                st.session_state.pop("aeg_native_load_report", None)
                try:
                    with st.spinner("Checking the installed case, libraries and DYR in a private PSS®E worker…"):
                        report = native_preflight(profiles[choice], group.records)
                    if report.get("profile_sha256") != profile_hash:
                        raise ValueError("The registered profile changed. Review the current profile and rerun.")
                    st.session_state.aeg_native_load_report = (scope, report)
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(str(exc))
            previous = st.session_state.get("aeg_native_load_report")
            if previous and previous[0] == scope:
                st.json(previous[1])
        else:
            st.caption("PSS®E native model loading requires a registered, matching RAW/SAV + DYR package on a licensed Windows host. "
                       "DLLs are inspected by header and checksum here. SNP and SEQ files are retained for the vendor study.")


def _pscad_models(group: ModelSet) -> None:
    if group.references:
        st.markdown("**Workspace projects**")
        rows = pd.DataFrame(group.references)
        rows["status"] = rows.attached.map(lambda f: "Attached" if f else "Supply this project")
        st.dataframe(rows[["namespace", "role", "path", "status"]], hide_index=True, use_container_width=True)
    if group.simulation_sets:
        st.caption("Declared simulation sets · " + ", ".join(group.simulation_sets))
    if group.projects:
        name = st.selectbox("Project or library", list(group.projects), key=f"aeg_project_member_{group.identity}")
        if st.button("Open selected schematic"):
            st.session_state.aeg_native_document = group.projects[name]
            st.session_state.pop("aeg_pscad_download", None)
            st.session_state.aeg_native_files_open = False
            st.rerun()
    if group.names(".inf") or group.names(".out"):
        from .aeg_emt import read_channels
        from .aeg_specialist import _channels
        try:
            files = {n: group.data[n] for n in group.names(".inf") + group.names(".out")}
            meta, frame = read_channels(files)
            st.markdown("**Attached recorded waveforms**")
            _channels(meta, frame, key="aeg_attached_"+group.identity[:12])
        except ValueError as exc:
            st.warning(str(exc))
    if group.names(".psout"):
        st.caption("Export PSCAD binary output as a matching ASCII INF and OUT set for waveform inspection.")


def replace_companions(group: ModelSet, companions: list[tuple[str, bytes]]) -> ModelSet:
    """Build an independent replacement and preserve every edited project or reject the change."""
    if group.filename in group.data:
        files = checked_files(group.filename, [(group.filename, group.data[group.filename]), *companions])
        updated = open_model_set(group.filename, files)
    elif not companions and group.filename.lower().endswith(".dll"):
        # Executable uploads retain their fingerprint and PE metadata only.
        row = next(record.copy() for record in group.records if record["filename"] == group.filename)
        updated = ModelSet(group.filename, group.family, [row], {})
    else:
        raise ValueError("Open the original primary file again to attach a new companion set.")
    for name, old in group.projects.items():
        project = updated.projects.get(name)
        if project is not None and old.digest == project.digest:
            updated.projects[name] = old
        elif old.edits:
            raise ValueError(f"Replacing the companions would discard unsaved edits in {name}. "
                             "Keep the same project, restore its original values, or save and reopen your working copy.")
    updated.note = group.note
    return updated


def model_files_view(group: ModelSet | None, case: AegCase | None = None) -> None:
    """Display original inputs, model qualification and the corresponding study tools."""
    if group is None and case is not None and case.source_data is not None and case.source_filename:
        if Path(case.source_filename).suffix.lower() in PSSE_ROLES:
            group = open_model_set(case.source_filename, {case.source_filename: case.source_data})
            st.session_state.aeg_model_set = group
    if group is None:
        st.info("Open case accepts a primary case and its companion files together. Select a RAW with its DYR and DLLs, or a PSCAD project with its workspace and libraries.")
        return
    st.markdown(f"**{group.family} model files**")
    st.dataframe(pd.DataFrame(group.records), hide_index=True, use_container_width=True, column_config={
        "filename": "File", "role": "Use", "bytes": st.column_config.NumberColumn("Size (bytes)"),
        "sha256": "SHA-256", "machine": "Binary architecture"})
    if group.note:
        st.warning(group.note)
    st.download_button("Save file manifest", json.dumps(group.manifest(), indent=2), "study-inputs.json", "application/json")
    if group.family == "PSCAD":
        _pscad_models(group)
    else:
        _psse_models(group)
    if group.filename in group.data or len(group.records) > 1:
        with st.expander("Attach or replace companion files"):
            from .aeg_model_set import PSCAD_EXTERNAL_ROLES
            types = PSCAD_ROLES | PSCAD_EXTERNAL_ROLES if group.family == "PSCAD" else PSSE_ROLES
            can_read_primary = group.filename in group.data
            uploads = st.file_uploader("New companion set", type=[e[1:] for e in types], accept_multiple_files=True,
                                       key="aeg_replace_"+group.identity, disabled=not can_read_primary)
            st.caption("Keep the current primary file and replace its companions. Edited projects must be kept with the same source bytes.")
            apply = st.button("Apply companion set", disabled=not uploads or not can_read_primary)
            clear = len(group.records) > 1 and st.button("Remove all companions")
            if apply or clear:
                try:
                    selected = [] if clear else uploads
                    if len(selected) > 31 or sum(f.size for f in selected) + len(group.data.get(group.filename, b"")) > SET_LIMIT:
                        raise ValueError("Select at most 32 files and 32 MiB including the primary file.")
                    updated = replace_companions(group, [(f.name, f.getvalue()) for f in selected])
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state.aeg_model_set = updated
                    native = st.session_state.get("aeg_native_document")
                    if native is group:
                        st.session_state.aeg_native_document = updated
                    elif native is not None and group.family == "PSCAD":
                        st.session_state.aeg_native_document = updated.projects.get(native.filename, updated)
                    st.rerun()
