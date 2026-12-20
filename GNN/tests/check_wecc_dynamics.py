"""Run one offline WECC scale stage and check every sample against the original system."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from GNN.aeg_dynamic_case import _check_dynamic_raw, _offline_budget, run_pair, validate_dyr
from GNN.raw_interchange import _source_records
from GNN.tests.wecc_scale import FAULT_BUS, replica_bus, wecc_pair

if TYPE_CHECKING:
    import pandas as pd

START, DURATION, STOP, X = 0.1, 0.1, 0.5, 0.01
LIMITS = {"initial_phasor_pu": 2e-5, "phasor_pu": 1e-3, "rotor_rad": 2e-3, "speed_pu": 2e-5}


def compare(raw: bytes, dyr: bytes, copies: int, report: dict, frame: pd.DataFrame) -> dict[str, float]:
    """Compute worst absolute errors over all buses, machines, replicas and times."""
    import numpy as np
    from GNN.tests.wecc_reference import solve_reference

    _, tables = _source_records(raw)
    t = frame.time_s.to_numpy(copy=True)
    for switch in (START, START + DURATION):
        at_switch = np.isclose(t, switch, atol=1e-10, rtol=0)
        if at_switch.sum() != 1:
            raise RuntimeError("Expected one sample at each switching instant.")
        t[at_switch] = switch
    v, delta, omega = solve_reference(raw, dyr, t, start_s=START, clear_s=START + DURATION, xf_pu=X)
    channels = {(meta["quantity"], int(meta["source_bus"])): key
                for key, meta in report["state_channels"].items()}
    errors = dict.fromkeys(LIMITS, 0.0)
    for copy in range(copies):
        buses = [replica_bus(int(b[0]), copy) for b in tables["bus"]]
        gens = [replica_bus(int(g[0]), copy) for g in tables["generator"]]
        vm = frame[[f"bus_{b}_vm_pu" for b in buses]].to_numpy()
        va = frame[[channels["Bus angle", b] for b in buses]].to_numpy()
        angles = frame[[channels["Rotor angle", b] for b in gens]].to_numpy()
        speeds = frame[[channels["Rotor speed", b] for b in gens]].to_numpy()
        diff = abs(vm * np.exp(1j * np.deg2rad(va)) - v)
        for key, values in (("initial_phasor_pu", diff[0]), ("phasor_pu", diff),
                            ("rotor_rad", abs(np.deg2rad(angles) - delta)), ("speed_pu", abs(speeds - omega))):
            if not np.isfinite(values).all():
                raise RuntimeError(f"Nonfinite comparison for {key}.")
            errors[key] = max(errors[key], float(values.max()))
    return errors


def check_stage(folder: Path, copies: int, pycode: Path, *, preflight: bool = False) -> dict:
    """Exercise the original WECC pair or one explicitly synthesized scale stage."""
    started = perf_counter()
    raw = (folder / "wecc.raw").read_bytes()
    dyr = (folder / "wecc_gencls.dyr").read_bytes()
    network, models = wecc_pair(raw, dyr, copies)
    _, tables = _source_records(network)
    _check_dynamic_raw(tables)
    counts = validate_dyr(models, {(int(r[0]), r[1]) for r in tables["generator"]})
    budget = _offline_budget(tables, counts, STOP, True)
    result = dict(copies=copies, raw_sha256=sha256(network).hexdigest(), dyr_sha256=sha256(models).hexdigest(),
                  budget=budget, preflight_s=perf_counter() - started, preflight_only=preflight)
    if not preflight:
        if not (pycode / "__init__.py").is_file():
            raise ValueError("Select an existing trusted ANDES 2.0.0 generated-code directory.")
        with TemporaryDirectory() as tmp:
            case, dynamic = Path(tmp) / "test.raw", Path(tmp) / "test.dyr"
            case.write_bytes(network)
            dynamic.write_bytes(models)
            begin = perf_counter()
            report, frame = run_pair(case, dynamic, FAULT_BUS, DURATION, pycode, offline_tds=True,
                                     include_states=True, start_s=START, stop_s=STOP, xf_pu=X / copies)
            solved = perf_counter()
            errors = compare(raw, dyr, copies, report, frame)
            vm = frame[f"bus_{FAULT_BUS}_vm_pu"]
            result.update(adapter_s=solved - begin, reference_and_comparison_s=perf_counter() - solved,
                          executed_at_utc=report["executed_at_utc"], study_script_sha256=report["study_script_sha256"],
                          source_settings=report["source_settings"], swing=report["initial_ac"]["swing"],
                          min_fault_bus_vm_pu=float(vm.min()), final_fault_bus_vm_pu=float(vm.iloc[-1]),
                          versions=report["versions"], event=report["event"], simulation=report["simulation"],
                          max_errors=errors, limits=LIMITS, passed=all(errors[k] <= LIMITS[k] for k in LIMITS))
    if sys.platform in {"linux", "darwin"}:
        import resource
        result["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024)
    return result


def main() -> None:
    """Run one requested stage. A numerical mismatch gives a nonzero exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Installed ANDES cases/wecc directory")
    parser.add_argument("--copies", type=int, choices=range(1, 13), required=True)
    parser.add_argument("--pycode-dir", type=Path, default=Path(sys.prefix) / "pycode")
    parser.add_argument("--preflight-only", action="store_true", help="Parse and budget only, without a solve")
    args = parser.parse_args()
    result = check_stage(args.folder, args.copies, args.pycode_dir, preflight=args.preflight_only)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("passed") is False:
        raise SystemExit("WECC numerical comparison failed.")


if __name__ == "__main__":
    main()
