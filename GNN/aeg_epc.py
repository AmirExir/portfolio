"""Open eligible PSLF EPC snapshots as source-identified, fixed-control working copies."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .ac_solver_settings import SOLVER
from .aeg_case import AegCase, _complete, _from_tables, _mark_generators
from .aeg_matpower import _check_inputs
from .aeg_raw import _key
from .pslf_case import STATE_VA_TOLERANCE_DEG, STATE_VM_TOLERANCE_PU, _source_rows, inspect_epc


SNAPSHOT_NOTE = "! AEGLab fixed-control snapshot v1. Regulating bus VSCHED is the working voltage target."


def _has_snapshot_note(data: bytes) -> bool:
    """Identify the fixed-control working snapshot declaration in the EPC comment block."""
    lines = data.decode("latin1").splitlines()
    return any(line.strip().lower() == "comments" and lines[n + 1].strip() == SNAPSHOT_NOTE
               for n, line in enumerate(lines[:-1]))


def load_epc(name: str, data: bytes, digest: str) -> AegCase:
    """Require supported records, device-by-device mapping and a complete source bus-state replay."""
    import pandapower as pp
    import powerio

    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.epc"
            path.write_bytes(data)
            inventory = inspect_epc(path, replay=False)
        if inventory["replay_limitations"]:
            raise ValueError("EPC cannot be edited. " + " ".join(inventory["replay_limitations"]))
        network = powerio.parse(data, format="pslf", name="source.epc").value
        _, records = _source_rows(data)
        if any(int(fields[1]) not in (0, int(key[0])) for key, fields in records.get("generator", [])):
            raise ValueError("Remote EPC generator voltage regulation is outside the editable profile.")
        for item in network.branches:
            if (item["g_fr"] or item["g_to"] or not np.allclose(
                    [item["b_fr"], item["b_to"]], item["b"] / 2, rtol=0, atol=1e-10)):
                raise ValueError("Asymmetric terminal or conductive branch shunts require a separate EPC model.")
        ppc = network.to_ppc()
    except (powerio.PowerIOError, KeyError, IndexError) as exc:
        raise ValueError(f"Invalid or unsupported EPC records: {exc}") from exc
    _check_inputs(ppc)
    if not all(np.isfinite(ppc[k]).all() for k in ("bus", "branch", "gen")):
        raise ValueError("The editable EPC projection contains non-finite inputs.")
    source = pd.DataFrame(inventory["buses"])
    bus = ppc["bus"]
    if not np.array_equal(bus[:, 0], source.bus_id):
        raise ValueError("Converted bus identities differ from the original EPC.")
    ppc["bus_name"] = source.name.tolist()
    if _has_snapshot_note(data):
        # The derived format explicitly stores the working voltage *target* in
        # VSCHED even when reactive limits drive the solved magnitude away from it.
        targets = {int(key[0]): float(fields[1]) for key, fields in records["bus"]}
        voltage_control = "AEGLab fixed-control snapshot: local voltage targets come from the bus VSCHED fields."
    else:
        targets = source.set_index("bus_id").source_voltage_pu.to_dict()
        voltage_control = "Regulated voltages use the archived bus magnitudes."
    ppc["gen"][:, 5] = pd.Series(ppc["gen"][:, 0]).map(targets)
    if not np.isfinite(ppc["gen"][:, 5]).all() or np.any(ppc["gen"][:, 5] <= 0):
        raise ValueError("The EPC generator voltage schedule contains an invalid target.")
    bus[:, 2:6] = 0  # Restore each original load and shunt as a separately switchable record below.
    net, buses, branches = _from_tables(ppc, 60.0)
    source_br = pd.DataFrame(inventory["branches"])
    if not np.array_equal(source_br[["from_bus", "to_bus"]], branches[["from_bus", "to_bus"]]):
        raise ValueError("EPC conversion changed source circuit order.")
    branches["circuit_id"] = source_br.circuit_id
    branches["section"] = source_br.section
    branches["kind"] = source_br.kind.map({"transformer": "Transformer", "branch": "Line"})
    branches["branch_id"] = [_key("line" if b.kind == "branch" else "transformer", b.from_bus, b.to_bus, b.circuit_id)
                             for b in source_br.itertuples()]
    branches.loc[branches.rating_mva >= 9999, "rating_mva"] = np.nan
    branches[["emergency_rating_mva", "rate_c_mva"]] = np.nan
    devices = pd.DataFrame(inventory["devices"])
    generators = devices[devices.kind.eq("generator")]
    if (not np.array_equal(generators.bus_id, ppc["gen"][:, 0])
            or not np.array_equal(generators.source_status, ppc["gen"][:, 7])):
        raise ValueError("Source generator row or service status changed in EPC conversion.")
    _mark_generators(net, [_key("generator", r.bus_id, r.device_id) for r in generators.itertuples()])
    for table, group in net._from_ppc_lookups["gen"].groupby("element_type"):
        net[table].loc[group.element.astype(int), "source_device_id"] = generators.iloc[group.index].device_id.to_numpy()
    for table_name, original, selection in (("load", network.loads, ("load",)), ("shunt", network.shunts, ("shunt", "svd"))):
        parsed = pd.DataFrame(original)
        keys = devices[devices.kind.isin(selection)]
        if parsed.empty and keys.empty:
            continue
        if (not np.array_equal(parsed.bus, keys.bus_id) or not np.array_equal(parsed.in_service, keys.source_status)):
            raise ValueError(f"Unable to match each EPC {table_name} record and its service status.")
        source_keys = [_key(r.kind, r.bus_id, r.device_id) for r in keys.itertuples()]
        kw = dict(name=keys.device_id.to_numpy(), in_service=parsed.in_service.to_numpy())
        if table_name == "load":
            created = pp.create_loads(net, parsed.bus.to_numpy(), p_mw=parsed.p.to_numpy(), q_mvar=parsed.q.to_numpy(), **kw)
        else:
            created = pp.create_shunts(net, parsed.bus.to_numpy(), p_mw=parsed.g.to_numpy(), q_mvar=-parsed.b.to_numpy(), **kw)
        net[table_name].loc[created, "source_key"] = source_keys
        net[table_name].loc[created, "source_device_id"] = keys.device_id.to_numpy()
        if table_name == "shunt":
            net.shunt.loc[created, "source_kind"] = np.where(keys.kind == "svd", "Switched shunt (fixed setting)", "Shunt")
    # This is the actual editable net with the same Q-limit options as subsequent studies.
    # A prior replay of a different projection is not a sufficient check of this import.
    try:
        pp.runpp(net, **SOLVER)
    except (pp.LoadflowNotConverged, UserWarning, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"The converted EPC base case failed its AC acceptance solve: {exc}") from exc
    ref = net.ext_grid.bus.iloc[0]
    solved = net.res_bus.loc[source.bus_id]
    saved = source.set_index("bus_id")
    delta_angles = ((solved.va_degree - solved.at[ref, "va_degree"])
                    - (saved.source_angle_deg - saved.at[ref, "source_angle_deg"]))
    vm_error = np.max(np.abs(solved.vm_pu.to_numpy() - saved.source_voltage_pu.to_numpy()))
    va_error = np.max(np.abs((delta_angles.to_numpy() + 180) % 360 - 180))
    if (not net.converged or not np.isfinite([vm_error, va_error]).all()
            or vm_error > STATE_VM_TOLERANCE_PU or va_error > STATE_VA_TOLERANCE_DEG):
        raise ValueError(f"Editable EPC fails the saved-state comparison: {vm_error:g} pu and {va_error:g} degrees.")
    return _complete("upload-" + digest, name, digest, net, buses, branches,
                     ("PowerIO 0.12.5 PSLF EPC. Positive-sequence fixed tap, shunt setting, generator MW and local voltage controls. 60 Hz assumed.",
                      voltage_control,
                      f"Editable base-case maximum saved-state differences: {vm_error:.3g} pu and {va_error:.3g} degrees relative to the reference bus.",
                      "Source load, generator, shunt and switched-shunt IDs are retained. Rate 1 is used where positive and below 9999 MVA. Emergency ratings are unqualified. Schematic coordinates.",
                      *inventory["diagnostics"]))
