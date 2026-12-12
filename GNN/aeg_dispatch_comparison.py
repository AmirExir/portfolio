"""Compare fixed and headroom voltage audit exports on the same sampled hours and outages."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from .aeg_interconnection_audit import _aggregate
from .output_files import new_output


_MATCH = ("case_id", "source_sha256", "bus_id", "peak_mw", "power_factor", "limits", "outages",
          "checkpoint_sha256", "checkpoint_target", "cutoff", "assessed_buses", "seed", "profile_hours",
          "selected_hours", "solver", "reference_acceptance", "screen_device", "screen_torch_version",
          "screen_runner_sha256", "audit_runner_sha256", "reference_adapter_sha256", "reference_pipeline_sha256")


def _states(report: dict, dispatch: str) -> dict:
    meta = report["metadata"]
    if report["schema_version"] != 1 or meta["case_id"] != "activsg2000" or meta["dispatch"] != dispatch:
        raise ValueError(f"Expected an ACTIVSg2000 {dispatch} sample verification export.")
    expected = {(h, outage) for h in meta["selected_hours"] for outage in [None, *meta["outages"]]}
    states = {}
    for row in report["rows"]:
        key = row["hour"], row["outage"]
        if key in states or row["status"] not in ("accepted", "rejected"):
            raise ValueError(f"Duplicate or invalid {dispatch} state at {key}.")
        if row["status"] == "accepted":
            if (row["ac_status"] != "converged" or row["source_limit_violations"]
                    or row["assessed_bus_states"] != meta["assessed_buses"]):
                raise ValueError(f"Inconsistent AC eligibility at {key}.")
            for counts in (row, row["intact_prior"]):
                values = [counts[k] for k in ("detected", "missed", "false_alerts", "in_range")]
                if any(type(v) is not int or v < 0 for v in values) or sum(values) != meta["assessed_buses"]:
                    raise ValueError(f"Invalid confusion counts at {key}.")
            prior = row["intact_prior"]
            if row["detected"] + row["missed"] != prior["detected"] + prior["missed"]:
                raise ValueError(f"The GNN and baseline disagree on the number of AC violations at {key}.")
        states[key] = row
    if not expected or states.keys() != expected:
        raise ValueError(f"The {dispatch} export does not cover exactly the sampled hours and network states.")
    return states


def compare_dispatch_audits(fixed: dict, headroom: dict) -> dict:
    """Pool counts on the intersection of eligible states while reporting coverage separately."""
    try:
        scenarios = {"fixed": _states(fixed, "fixed"), "headroom": _states(headroom, "headroom")}
        meta = fixed["metadata"]
        for key in _MATCH:
            if meta[key] != headroom["metadata"][key]:
                raise ValueError(f"Different {key} in the two audits. Repeat both screens with matching settings.")
        shared = []
        for key, first in scenarios["fixed"].items():
            second = scenarios["headroom"][key]
            if any(first[k] != second[k] for k in ("background_factor", "project_fraction", "requested_mw")):
                raise ValueError(f"Sampled demand differs at {key}.")
            if first["status"] == second["status"] == "accepted":
                shared.append(key)
        scores = {name: dict(all_states=_aggregate(list(states.values())),
                             matched_states=_aggregate([states[key] for key in shared]))
                  for name, states in scenarios.items()}
        identity = {k: meta[k] for k in _MATCH}
        identity.update(created_utc=datetime.now(timezone.utc).isoformat(),
                        comparison_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                        dispatch_code_sha256=headroom["metadata"]["dispatch_code_sha256"],
                        interpretation="Matched states use the same demand and topology. Dispatch can change the "
                                       "AC violations. F1 compares each screen with its own AC reference.")
    except (KeyError, TypeError) as exc:
        raise ValueError("Supply complete fixed and headroom sample verification JSON exports.") from exc
    return dict(schema_version=1, metadata=identity, scenarios=scores, matched_count=len(shared),
                matched_states=[dict(hour=h, outage=outage) for h, outage in shared])


def main() -> None:
    """Compare two exported audits and optionally save a new, fingerprinted comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("headroom", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        fixed, headroom = args.fixed.read_bytes(), args.headroom.read_bytes()
        result = compare_dispatch_audits(json.loads(fixed), json.loads(headroom))
        result["metadata"]["audit_sha256"] = dict(fixed=sha256(fixed).hexdigest(), headroom=sha256(headroom).hexdigest())
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with new_output(args.output) as temp:
                temp.write_text(text + "\n", encoding="utf-8")
            print(f"{result['matched_count']} matched states. Saved {args.output}")
        else:
            print(text)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot compare the dispatch audits. {exc}\n")


if __name__ == "__main__":
    main()
