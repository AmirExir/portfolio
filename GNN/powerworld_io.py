"""Read PowerWorld static case inventories and export native PWB with licensed Windows SimAuto."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import version
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .output_files import new_output


DEMO_PWB = Path(__file__).resolve().parent / "demo" / "powerworld" / "Texas2000_June2016.pwb.gz"
DEMO_PWB_SHA256 = "173cc2d98d0b1e83cdb504948d9b3394d82f07bd885cecbd4840c30d9e214556"
MAX_CASE_BYTES = 64 * 1024 * 1024


def _case_bytes(path: Path) -> tuple[str, bytes]:
    extension = path.suffix.lower()
    compressed = extension == ".gz"
    if compressed:
        extension = path.with_suffix("").suffix.lower()
    if extension not in (".aux", ".pwb"):
        raise ValueError("Select a PWB case or AUX data file, optionally compressed with gzip. PWD is a drawing.")
    if path.stat().st_size > MAX_CASE_BYTES:
        raise ValueError("PowerWorld inventory is limited to a 64 MiB source.")
    with (gzip.open(path, "rb") if compressed else path.open("rb")) as stream:
        data = stream.read(MAX_CASE_BYTES + 1)
    if not data or len(data) > MAX_CASE_BYTES:
        raise ValueError("PowerWorld source is empty or exceeds the 64 MiB expanded input limit.")
    return extension, data


def _read_powerworld(path: Path | None = None) -> tuple[dict, object]:
    """Decode a memory source once for read-only inspection or qualified replay."""
    try:
        import powerio
    except ImportError as exc:
        raise RuntimeError("Install powerio==0.12.5 for local PWB/AUX inventory.") from exc
    if version("powerio") != "0.12.5":
        raise ValueError("Use the verified powerio==0.12.5 inventory reader.")
    path = DEMO_PWB if path is None else Path(path)
    extension, data = _case_bytes(path)
    digest = hashlib.sha256(data).hexdigest()
    if path.resolve() == DEMO_PWB.resolve() and digest != DEMO_PWB_SHA256:
        raise ValueError("The packaged public PowerWorld binary has changed.")
    try:
        parsed = powerio.parse(data, format="pwb" if extension == ".pwb" else "powerworld")
        network = parsed.value
        if not network.n_buses:
            raise ValueError("No bus records were decoded. An AUX fragment is insufficient for a case inventory.")
        buses = [{"bus_id": b["id"], "name": b.get("name"), "bus_type": b["kind"], "nominal_kv": b["base_kv"], "source_voltage_pu": b["vm"],
                  "source_angle_deg": b["va"]} for b in network.buses]
        branches = [{"reader_uid": b["uid"], "from_bus": b["from_id"], "to_bus": b["to_id"],
                     "in_service": b["in_service"],
                     "rating_a_mva": b["rate_a"] if math.isfinite(b["rate_a"]) and b["rate_a"] > 0 else None}
                    for b in network.branches]
        loads, units = network.loads, network.generators
    except powerio.PowerIOError as exc:
        raise ValueError(f"PowerIO could not decode the {extension} case: {exc}") from exc
    bus_ids = {b["bus_id"] for b in buses}
    if len(bus_ids) != len(buses) or any(b["from_bus"] not in bus_ids or b["to_bus"] not in bus_ids for b in branches):
        raise ValueError("The decoded inventory has duplicate buses or unresolved circuit terminals.")
    diagnostics = [{"code": d.code, "severity": d.severity, "message": d.message} for d in parsed.diagnostics]
    reference_count = sum(b["bus_type"] == "REF" for b in buses)
    if not reference_count:
        diagnostics.append({"code": "NO_DECODED_REFERENCE_BUS", "severity": "warning",
                            "message": "The decoded bus types contain no reference bus. "
                                       "The case requires reconciliation with its native source before a power-flow solve."})
    report = {
        "case": "Texas 2000, June 2016 PowerWorld PWB" if digest == DEMO_PWB_SHA256 else path.name,
        "source_sha256": digest, "engine": "PowerIO 0.12.5", "mode": "read_only_inventory",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {"bus_count": len(buses), "branch_count": len(branches), "generator_count": len(units),
                    "load_count": len(loads), "shunt_count": network.n_shunts, "base_mva": network.base_mva,
                    "online_generator_count": sum(g["in_service"] for g in units),
                    "source_load_mw": sum(load["p"] for load in loads if load["in_service"]),
                    "reference_bus_count": reference_count, "three_winding_transformer_count": network.n_transformers_3w, "hvdc_count": network.n_hvdc,
                    "switch_count": network.n_switches},
        "diagnostics": diagnostics,
        "assumptions": ["Inventory reflects the static objects decoded by PowerIO. Its PWB reader is reverse engineered.",
                        "Numeric fields reflect the reader projection and can include format defaults. "
                        "AUX defaults to 100 MVA where the system base is absent.",
                        "Reader UIDs identify projected circuit rows. Native protection and control models require separate checks."],
        "buses": buses, "branches": branches,
    }


    return report, network


def inspect_powerworld(path: Path | None = None) -> dict:
    """Read inventoried PWB or AUX fields and parser diagnostics without running a solve."""
    report, _ = _read_powerworld(path)
    return report


def _checked(operation: str, response: tuple | list | str) -> None:
    if isinstance(response, str):
        message = response
    elif isinstance(response, (tuple, list)) and len(response) == 1 and isinstance(response[0], str):
        message = response[0]
    else:
        raise RuntimeError(f"SimAuto {operation} returned an unexpected response.")
    if message.strip():
        raise RuntimeError(f"SimAuto {operation} failed: {message}")


def export_pwb_raw(source: Path, output: Path) -> None:
    """Open a local PWB copy in a fresh SimAuto process and publish a new PTI33 RAW file."""
    source = Path(source).resolve(strict=True)
    output = Path(output)
    if source.suffix.lower() != ".pwb" or output.suffix.lower() != ".raw":
        raise ValueError("Supply a PWB input and a new .raw destination.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if os.name != "nt":
        raise RuntimeError("PWB to PTI33 export requires licensed PowerWorld Simulator with Windows SimAuto.")
    try:
        from win32com.client import DispatchEx
    except ImportError as exc:
        raise RuntimeError("Install pywin32 in the licensed Windows SimAuto environment.") from exc
    _export_with_simauto(source, output, DispatchEx("pwrworld.SimulatorAuto"))


def _export_with_simauto(source: Path, output: Path, sim) -> None:
    """Check every vendor response and publish a verified revision-33 export atomically."""
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        copy = folder / "input.pwb"
        intermediate = folder / "export.raw"
        shutil.copyfile(source, copy)
        _checked("OpenCase", sim.OpenCase(str(copy)))
        try:
            _checked("SaveCase", sim.SaveCase(str(intermediate), "PTI33", False))
        finally:
            _checked("CloseCase", sim.CloseCase())
        if not intermediate.is_file() or not intermediate.stat().st_size:
            raise RuntimeError("SimAuto returned success without writing a nonempty RAW file.")
        with intermediate.open("rb") as raw:
            header = raw.readline(4096).split(b"/", 1)[0].split(b",")
        if len(header) < 3 or header[2].strip() != b"33":
            raise ValueError("PowerWorld export did not declare PTI RAW revision 33.")
        with new_output(output) as target:
            shutil.copyfile(intermediate, target)
