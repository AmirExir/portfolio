"""Reproduce the published one-line excerpt of the verified ACTIVSg2000 walkthrough."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .ieee_benchmark import SOLVER
from .network_explorer import load_network
from .predict_activs import predict


PROJECT = Path(__file__).resolve().parent
DESTINATION = PROJECT.parent / "assets/data/gnn-oneline.json"


def build_example() -> dict:
    """Keep both terminals of the example opening and every circuit among their neighbors."""
    public = PROJECT / "demo/ieee"
    case = public / "case_ACTIVSg2000.m"
    seed, index = 12345, 0
    predictions = predict(public / "activsg2000-prior-voltage.gmodel", case, seed, index,
                          "line-open", verify_ac=True)
    if set(predictions.verification_status) != {"solved_within_study_acceptance"}:
        raise ValueError("The example requires an accepted independent AC solution.")
    verified = predictions.set_index("source_bus_id", verify_integrity=True)
    opened, = verified.opened_matpower_branch_row_1based.unique()
    model = load_network("activsg2000", source_case=case, opened_branch_row=int(opened))
    if set(verified.source_case_sha256) != {model.source_sha256}:
        raise ValueError("The identified source topology differs from the AC solution.")
    branches = model.branches
    match = branches.loc[branches.source_row.eq(opened)]
    if len(match) != 1 or bool(match.iloc[0].in_service):
        raise ValueError("The verified opening must match one open source circuit.")
    ends = [int(match.iloc[0][field]) for field in ("from_bus", "to_bus")]
    incident = branches[branches.from_bus.isin(ends) | branches.to_bus.isin(ends)]
    selected = set(incident.from_bus) | set(incident.to_bus)
    inside = branches[branches.from_bus.isin(selected) & branches.to_bus.isin(selected)]

    buses = []
    for bus_id in sorted(selected):
        ref = verified.loc[bus_id]
        buses.append({
            "id": int(bus_id),
            "nominal_kv": float(ref.nominal_kv),
            "verified_voltage_pu": round(float(ref.verified_voltage_pu), 6),
            "predicted_violation": bool(ref.predicted_voltage_violation),
            "verified_violation": bool(ref.verified_voltage_violation),
        })
    circuits = [{
        "row": int(branch.source_row),
        "from_bus": int(branch.from_bus),
        "to_bus": int(branch.to_bus),
        "in_service": bool(branch.in_service),
        "rating_mva": float(branch.rating_mva),
    } for branch in inside.sort_values("source_row").itertuples()]
    return {
        "case": "ACTIVSg2000", "seed": seed, "index": index, "condition": "line-open",
        "opened_row": int(opened), "source_sha256": model.source_sha256,
        "model_sha256": str(verified.model_sha256.iloc[0]),
        "source_release": "MATPOWER 8.1",
        "source_code_sha256": {
            name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
            for name in ("activs_source.py", "predict_activs.py", "ieee_benchmark.py", "export_public_oneline.py")
        },
        "solver": {"engine": "pandapower", "version": version("pandapower"), "options": SOLVER},
        "rating_basis": "MATPOWER RATE_A, continuous MVA",
        "verification": "solved_within_study_acceptance",
        "voltage_limits_pu": [float(verified.lower_limit_pu.iloc[0]), float(verified.upper_limit_pu.iloc[0])],
        "comparison_tolerance_pu": float(verified.comparison_tolerance_pu.iloc[0]),
        "buses": buses, "branches": circuits,
    }


def main() -> None:
    """Export or verify the public synthetic operating-point excerpt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    replay = build_example()
    if args.check:
        published = json.loads(DESTINATION.read_text(encoding="utf-8"))
        timestamp = datetime.fromisoformat(published.pop("generated_at_utc"))
        if timestamp.utcoffset() != timezone.utc.utcoffset(None) or published != replay:
            raise SystemExit("Published one-line differs from the reconstructed case.")
    else:
        replay["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        with NamedTemporaryFile(mode="w", dir=DESTINATION.parent, encoding="utf-8", delete=False) as handle:
            json.dump(replay, handle, indent=2, allow_nan=False)
            handle.write("\n")
        Path(handle.name).replace(DESTINATION)
    print(DESTINATION)


if __name__ == "__main__":
    main()
