"""Individually editable devices in the qualified February 2018 public PowerWorld AUX snapshot."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ac_solver_settings import SOLVER
from .activs_geography import AUX_SHA256, _aux_records
from .aeg_case import AegCase, _complete, _from_tables
from .aeg_raw import _key
from .case_terminal_flows import source_terminal_flows
from .network_explorer import _overview_positions
from .powerworld_case import _ppc, _terminal_flows


def load_aux(name: str, data: bytes, digest: str) -> AegCase:
    """Validate the individually editable source devices against archived bus and circuit states."""
    import pandapower as pp

    if digest != AUX_SHA256:
        raise ValueError("Editable AUX requires the February 2018 public ACTIVSg2000 case. Open other AUX files in Case workbench.")
    source = data.decode("latin1").replace("\r", "")
    tables = {k: pd.DataFrame(_aux_records(source, k)) for k in ("Bus", "Branch", "Gen", "Load", "Shunt")}
    ppc, _ = _ppc(tables)
    bus = ppc["bus"]
    units = tables["Gen"]
    gen_bus = units.BusNum.astype(int)
    online = units.GenStatus.eq("Closed")
    ref = int(bus[bus[:, 1] == 3, 0].item())
    ref_units = units[gen_bus.eq(ref)]
    if len(ref_units) != 1 or not ref_units.GenStatus.eq("Closed").all():
        raise ValueError("The reference unit could not be uniquely identified.")
    # Omit aggregated devices and build all original per-unit injections from the text below.
    ppc["gen"] = ppc["gen"][ppc["gen"][:, 0] == ref]
    ppc["bus_name"] = tables["Bus"].BusName.tolist()
    bus[:, 2:6] = 0
    net, buses, branches = _from_tables(ppc, 60.0)
    net.ext_grid["source_key"] = [_key("generator", ref, ref_units.GenID.item())]
    net.ext_grid["source_device_id"] = [ref_units.GenID.item()]
    pv = np.isin(gen_bus, bus[bus[:, 1] == 2, 0])
    for use_fixed_q in (False, True):
        group = units[(gen_bus != ref) & ((~pv & online) == use_fixed_q)]
        kw = dict(buses=group.BusNum.astype(int).to_numpy(), p_mw=group.GenMWSetPoint.astype(float).to_numpy(),
                  sn_mva=group.GenMVABase.astype(float).to_numpy(), min_q_mvar=group.GenMVRMin.astype(float).to_numpy(),
                  max_q_mvar=group.GenMVRMax.astype(float).to_numpy(), min_p_mw=group.GenMWMin.astype(float).to_numpy(),
                  max_p_mw=group.GenMWMax.astype(float).to_numpy(), in_service=group.GenStatus.eq("Closed").to_numpy(),
                  name=group.GenID.to_numpy())
        if use_fixed_q:
            created = pp.create_sgens(net, q_mvar=group.GenMvrSetPoint.astype(float).to_numpy(), **kw)
            target = net.sgen
        else:
            created = pp.create_gens(net, vm_pu=group.GenVoltSet.astype(float).to_numpy(), **kw)
            target = net.gen
        target.loc[created, "source_key"] = [_key("generator", int(r.BusNum), r.GenID) for r in group.itertuples()]
        target.loc[created, "source_device_id"] = group.GenID.str.strip().to_numpy()
    for kind, frame in (("load", tables["Load"]), ("shunt", tables["Shunt"])):
        if kind == "load":
            ids = frame.LoadID.str.strip()
            indices = pp.create_loads(net, frame.BusNum.astype(int).to_numpy(), p_mw=frame.LoadSMW.astype(float).to_numpy(),
                                      q_mvar=frame.LoadSMVR.astype(float).to_numpy(), name=ids.to_numpy(),
                                      in_service=frame.LoadStatus.eq("Closed").to_numpy())
        else:
            ids = frame.ShuntID.str.strip()
            indices = pp.create_shunts(net, frame.BusNum.astype(int).to_numpy(), p_mw=frame.SSNMW.astype(float).to_numpy(),
                                       q_mvar=-frame.SSNMVR.astype(float).to_numpy(), name=ids.to_numpy(),
                                       in_service=frame.SSStatus.eq("Closed").to_numpy())
        net[kind].loc[indices, "source_key"] = [_key(kind, int(b), d) for b, d in zip(frame.BusNum, ids, strict=True)]
        net[kind].loc[indices, "source_device_id"] = ids.to_numpy()
    source_br = tables["Branch"]
    branches["circuit_id"], branches["kind"] = source_br.LineCircuit.str.strip(), source_br.BranchDeviceType
    branches["branch_id"] = [_key("transformer" if r.kind == "Transformer" else "line", r.from_bus, r.to_bus, r.circuit_id)
                             for r in branches.itertuples()]
    buses[["lon", "lat"]] = tables["Bus"][["Longitude:1", "Latitude:1"]].to_numpy(dtype=float)
    buses[["x", "y"]] = _overview_positions(buses[["lon", "lat"]].to_numpy())
    branches["route_lonlat"] = None
    branches["route_source"] = "Terminal connector"
    try:
        pp.runpp(net, **SOLVER)
    except (pp.LoadflowNotConverged, UserWarning, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"The editable AUX base case did not converge: {exc}") from exc
    voltage, angle = net.res_bus.loc[buses.bus_id, ["vm_pu", "va_degree"]].to_numpy().T
    vm = np.max(np.abs(voltage - bus[:, 7]))
    va = np.max(np.abs(angle - bus[:, 8]))
    reference = _terminal_flows(ppc, bus[:, 7] * np.exp(1j * np.deg2rad(bus[:, 8])))
    calculated = source_terminal_flows(net, branches[["from_bus", "to_bus"]].to_dict("records"))
    p = np.max(np.abs(calculated[:, [0, 2]] - reference.real))
    q = np.max(np.abs(calculated[:, [1, 3]] - reference.imag))
    if not np.isfinite([vm, va, p, q]).all() or vm > 1e-5 or va > 1e-4 or p > .002 or q > .03:
        raise ValueError(f"Editable AUX fails source comparison: {vm:g} pu, {va:g} degrees, {p:g} MW, {q:g} Mvar.")
    return _complete("upload-" + digest, name, digest, net, buses, branches,
                     ("PowerWorld February 2018 ACTIVSg2000 public AUX. Original bus, generator, load, shunt and circuit IDs. 60 Hz.",
                      "Individual on/off unit states and scheduled MW retained. Online units at a recorded aggregate reactive limit hold source Q. Other online units regulate locally. Offline AVR-enabled units use their voltage targets if enabled. Shunts retain their saved admittance.",
                      f"Base-case differences against the archive: {vm:.3g} pu, {va:.3g} degrees, {p:.3g} MW and {q:.3g} Mvar.",
                      "Synthetic source substation coordinates. Lines join terminal stations."))
