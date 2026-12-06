"""Dedicated Windows worker for ASPEN OneLiner v15 classical fault studies on temporary copies."""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
from uuid import UUID
from xml.etree import ElementTree as ET

CONNECTIONS = {"3PH": 0, "2LG-BC": 1, "1LG-A": 2, "LL-BC": 3}


def run_native_job(api: Any, job: dict, root: Path) -> dict:
    """Open a staged base, apply ordered changes, and inspect or solve. Fail on every warning code."""
    def checked(call: str, *args: Any) -> None:
        rc = getattr(api, call)(*args)
        if rc != api.OLXAPI_OK:
            raise ValueError(f"OneLiner {call} returned code {rc}. {api.ErrorString()}")

    if job["action"] not in ("inspect", "fault"):
        raise ValueError("Unknown OneLiner study action.")
    source = root / job["base"]
    changes = [root / name for name in job["changes"]]
    if (source.suffix.lower() not in (".olr", ".olx") or
        any(p.suffix.lower() not in (".chf", ".adx") for p in changes) or
        any(p.parent != root or not p.is_file() for p in (source, *changes))):
        raise ValueError("Invalid staged OneLiner case paths.")
    version = api.Version()
    parts = str(version).split(".")
    if len(parts) < 2 or parts[0] != "15" or not parts[1].isdigit() or int(parts[1]) < 8:
        raise ValueError(f"Native bridge needs ASPEN v15.8 or later in the v15 series for fault convergence reporting. Detected {version}.")
    rc = api.LoadDataFile(str(source), 0 if changes else 1, prt=False)
    if rc == api.OLXAPI_FAILURE:
        raise ValueError(f"OneLiner could not open the base. {api.ErrorString()}")
    try:
        if rc != api.OLXAPI_OK:
            raise ValueError(f"OneLiner reported a base-read anomaly (code {rc}).")
        for change in changes:
            checked("ReadChangeFile", str(change))
        result = {"engine": "ASPEN OneLiner · native OlxAPI", "version": version,
                  "created_utc": datetime.now(timezone.utc).isoformat()}
        if job["action"] == "inspect":
            command = ET.Element("EXPORTNETWORK", FORMAT="XML", DATATYPE="3", SCOPE="0",
                                 OUTPUTPATHNAME=str(root / "working.olx"))
            checked("Run1LPFCommand", ET.tostring(command, encoding="unicode"))
            return result
        # Resolve fresh GUID after all change files. Applying a file invalidates every prior handle.
        guid = "{" + str(UUID(job["bus_guid"])) + "}"
        bus = api.FindObj1LPF(guid)
        if bus <= 0 or api.EquipmentType(bus) != api.TC_BUS:
            raise ValueError("The selected bus GUID does not exist in the working native case.")
        kind, r, x = job["connection"], float(job["r_ohm"]), float(job["x_ohm"])
        if kind not in CONNECTIONS or r < 0 or not all(map(math.isfinite, (r, x))):
            raise ValueError("Invalid native fault connection or impedance.")
        flags = (ctypes.c_int * 4)()
        flags[CONNECTIONS[kind]] = 1
        options = (ctypes.c_double * 15)(1.)  # intact, close-in fault at supplied BUS handle
        checked("DoFault", bus, flags, options, (ctypes.c_int * 4)(), (ctypes.c_int * 100)(), r, x, 1)
        checked("PickFault", 1, 1)
        status = (ctypes.c_int * 50)(1, -1)  # v15 FT_vFlag selector 1; convergence code returned at [1].
        checked("GetData", api.HND_SC, api.FT_vFlag, ctypes.cast(status, ctypes.c_void_p))
        if status[1] != 0:
            raise ValueError(f"OneLiner did not confirm converged fault and prefault solutions (flag {status[1]}).")
        magnitudes, angles = (ctypes.c_double * 12)(), (ctypes.c_double * 12)()
        checked("GetSCCurrent", api.HND_SC, magnitudes, angles, 4)
        phases = []
        for i, phase in enumerate("ABC"):
            current, angle = magnitudes[i], angles[i]
            if current < 0 or not math.isfinite(current) or (current and not math.isfinite(angle)):
                raise ValueError("OneLiner returned an invalid phase-current result.")
            phases.append({"phase": phase, "rms_ka": current / 1000., "angle_deg": angle if current else None})
        return dict(result, fault=kind, bus_guid=guid, r_ohm=r, x_ohm=x, phase_currents=phases,
                    native_description_and_fault_options=api.FaultDescriptionEx(1, 2),
                    assumptions=["Classical intact bus fault using the native case and configured OneLiner fault preferences."])
    finally:
        checked("CloseDataFile")


def main() -> int:
    """Execute a private file-based request in a dedicated vendor Python process."""
    root = Path.cwd()
    try:
        import OlxAPI
        OlxAPI.InitOlxAPI(os.environ.get("AEGLAB_ASPEN_DIR", ""), prt=False)
        result = run_native_job(OlxAPI, json.loads((root / "request.json").read_text()), root)
        (root / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    except Exception as exc:
        # Vendor Python raises version-specific exceptions. Communicate the call failure to this session.
        (root / "error.txt").write_text(str(exc)[:2000], encoding="utf-8")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
