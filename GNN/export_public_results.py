"""Export aggregate evidence from the named public benchmark runs for offline display."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


PROJECT = Path(__file__).resolve().parent
SNAPSHOT_PATH = PROJECT.parent / "assets/data/gnn-study.json"
CASE_2000 = "ACTIVSg2000 · synthetic Texas transmission grid"
CASE_320 = "Oberrhein · 320-bus distribution model"


def _read(directory: Path, name: str) -> tuple[dict, str]:
    raw = (directory / name).read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _row(target: str, method_id: str, method: str, tp: int, fp: int, fn: int,
         observations: int, actual: int, *, mae: float | None = None, unit: str | None = None) -> dict:
    counts = (tp, fp, fn, observations, actual)
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Counts must be nonnegative integers")
    tn = observations - tp - fp - fn
    if tn < 0 or tp + fn != actual:
        raise ValueError("Counts disagree with the number of AC observations or violations")
    row = dict(target=target, method_id=method_id, method=method, tp=tp, fp=fp, fn=fn, tn=tn,
               actual=actual, observations=observations, precision=tp / (tp + fp) if tp + fp else None,
               recall=tp / actual if actual else None)
    if mae is not None:
        row.update(mae=mae, mae_unit=unit)
    return row


def _matrix_row(target: str, key: str, label: str, metrics: dict, total: int, positives: int) -> dict:
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    row = _row(target, key, label, tp, fp, fn, total, positives)
    if type(tn) is not int or row["tn"] != tn:
        raise ValueError("Confusion matrix disagrees with held-out support")
    return row


def _solver(version: str) -> str:
    return f"pandapower {version} · Newton–Raphson AC power flow"


def _voltage(directory: Path) -> dict:
    report, digest = _read(directory, "ieee/replay/activsg2000-prior-voltage.json")
    if report["case"] != "activsg2000" or report["solver"]["algorithm"] != "nr":
        raise ValueError("Expected the public ACTIVSg2000 Newton–Raphson voltage study")
    comparison = report["reference_voltage_comparison"]
    test_ids = set(comparison["splits"]["test"])
    cases = report["scenarios"]
    test = [r for r in cases if r["id"] in test_ids and r["status"] == "solved"]
    if len(test) != len(test_ids) or not test:
        raise ValueError("Held-out transmission voltage cases must have AC references")
    observations = sum(r["eligible_buses"] for r in test)
    actual = sum(r["voltage_flags"] for r in test)
    bounds = report["scope"]
    intact, opened = bounds["intact_voltage_pu"], bounds["post_line_open_voltage_pu"]
    methods = comparison["models"]
    comparisons = [("gnn_base", "GNN with intact base voltage", methods["base_context"]["test_validation_cutoff"]),
                   ("gnn_original", "GNN with original features", methods["original"]["test_validation_cutoff"]),
                   ("unchanged_base", "Unchanged base voltage", comparison["unchanged_base_voltage"])]
    return dict(id="tx_voltage", title="Transmission voltage", case=CASE_2000,
                solver=_solver(report["versions"]["pandapower"]),
                criteria=f"Above {bounds['nominal_kv_min_exclusive']:g} kV, screen outside {intact[0]:.2f}–"
                         f"{intact[1]:.2f} pu intact or {opened[0]:.2f}–{opened[1]:.2f} pu after a line opening.",
                scope="Intact and sampled line-opening scenarios share the same operating-family split. "
                      "Voltage bands are numerical references on the public case.",
                guide="GNN/ERCOT_CRITERIA.md", executed_at=report["executed_at"], report_sha256=digest,
                source_hashes={"case": report["case_sha256"], "model": comparison["checkpoint_sha256"]},
                coverage=dict(accepted=sum(r["status"] == "solved" for r in cases), attempted=len(cases),
                              test_cases=len(test), test_groups=len(comparison["split_groups"]["test"])),
                rows=[_matrix_row("Voltage", key, label, m, observations, actual) for key, label, m in comparisons])


def _thermal(directory: Path, voltage: dict) -> dict:
    report, digest = _read(directory, "ieee/thermal/activsg2000-thermal-evaluation.json")
    if report["case_sha256"] != voltage["source_hashes"]["case"]:
        raise ValueError("Thermal and voltage studies must use the same public transmission case")
    evaluation = report["evaluation"]
    support = evaluation["split_support"]["test"]
    summary = report["group_generator_summary"]
    n = summary["status_counts"]
    methods = (("gnn", "GNN at validation cutoff", "gnn_validation_cutoff"),
               ("dc_validation", "DC approximation at validation cutoff", "dc_validation_cutoff"),
               ("dc_physical", "DC approximation at 100% of rating", "dc_physical_cutoff"),
               ("branch_majority", "Branch training majority", "training_branch_majority"))
    return dict(id="tx_thermal", title="Transmission thermal loading", case=CASE_2000,
                solver=_solver(report["provenance"]["generator"]["software"]["pandapower"]),
                criteria="Maximum apparent power at either terminal above the source continuous rating in MVA.",
                scope="Intact redispatch only. Screening accuracy is conditional on AC convergence, generator "
                      f"capability and nodal balance checks. Overloads occurred in {support['positive_groups']} test groups.",
                guide="GNN/ACTIVS_THERMAL.md", executed_at=report["executed_at"], report_sha256=digest,
                source_hashes={"case": report["case_sha256"], "model": evaluation["checkpoint_sha256"]},
                coverage=dict(attempted=sum(n.values()), accepted=n["accepted"], test_cases=support["groups"],
                              positive_test_groups=support["positive_groups"]),
                rows=[_matrix_row("Thermal", key, label, evaluation["test"][src],
                                  support["branch_observations"], support["positives"])
                      for key, label, src in methods])


def _residual(directory: Path, thermal: dict) -> dict:
    """Publish continuous and alert metrics on the classifier's identical held-out dispatches."""
    trained, training_digest = _read(directory, "residual-evaluation.json")
    replay, replay_digest = _read(directory, "residual-original.json")
    hashes = thermal["source_hashes"]
    if (replay["panel"] != "original" or replay["case_sha256"] != hashes["case"]
            or trained["case_sha256"] != hashes["case"] or replay["seed"] != trained["seed"]
            or replay["residual_sha256"] != trained["checkpoint_sha256"]
            or replay["legacy_classifier_sha256"] != trained["classifier_sha256"]
            or replay["legacy_classifier_sha256"] != hashes["model"]):
        raise ValueError("Residual training, AC replay and public classifier sources disagree")
    attempted_ids = [f"intact-{r['index']:06d}" for r in replay["attempts"] if r["status"] == "accepted"]
    cohort = replay["cohorts"]["original_test"]
    coverage = thermal["coverage"]
    if (attempted_ids != trained["split_ids"]["test"] or len(attempted_ids) != len(replay["attempts"])
            or len(attempted_ids) != cohort["accepted"] or len(attempted_ids) != coverage["test_cases"]):
        raise ValueError("Residual AC validation must replay the original accepted test groups")
    old = thermal["rows"][0]
    rows = []
    for method, title, metrics in (("residual", "Residual GraphSAGE", cohort["residual"]),
                                   ("dc", "Base AC + DC change", cohort["dc"]),
                                   ("ridge", "Per-branch ridge", trained["test"]["branch_ridge"])):
        mae = metrics["loading_mae_pp"]
        if not isfinite(mae) or mae < 0 or metrics["observations"] != old["observations"]:
            raise ValueError("Residual loading errors require valid paired AC branch observations")
        review = metrics["validation_cutoff_percent"]
        if not isfinite(review) or review <= 0:
            raise ValueError("Expected a finite positive loading review threshold")
        for key, label, name in (("physical", "100% rating", "fixed_100"),
                                 ("validation", f"validation cutoff ({review:.3f}%)", "validation_threshold")):
            m = metrics[name]
            row = _row("Thermal", f"{method}_{key}", f"{title} · {label}",
                       m["tp"], m["fp"], m["fn"], old["observations"], old["actual"],
                       mae=mae, unit="percentage points")
            if row["tn"] != m["tn"]:
                raise ValueError("Residual alarm counts disagree with the AC test support")
            row["cutoff_percent"] = 100 if key == "physical" else review
            rows.append(row)
    previous = cohort["previous_classifier"]
    if any(old[key] != previous[key] for key in ("tp", "fp", "fn", "tn")):
        raise ValueError("Original classifier alarm count changed on the paired AC replay")
    rows.append({**old, "method_id": "previous_classifier", "method": "Earlier classifier · validation cutoff"})
    return dict(id="tx_residual", title="Transmission thermal residual regression", case=CASE_2000,
                solver=replay["solver"], criteria="Loading is the larger terminal MVA as a percentage of source Rate A. "
                    "A physical overload exceeds 100% by more than 0.00000001 percentage point. "
                    "Review cutoffs were selected using validation dispatches.",
                scope=f"Signed terminal MW and Mvar models on the same {len(attempted_ids)} intact test dispatches. "
                    f"AC found {old['actual']} overloads across {coverage['positive_test_groups']} dispatches. "
                    "Loading MAE is mean absolute error in percentage points of Rate A.",
                guide="GNN/ACTIVS_RESIDUAL.md", executed_at=replay["executed_at_utc"], report_sha256=replay_digest,
                source_hashes={"case": hashes["case"], "model": replay["residual_sha256"],
                               "classifier": hashes["model"], "training": training_digest},
                coverage=dict(coverage), rows=rows)


def _feeder(directory: Path) -> dict:
    meta, study_digest = _read(directory, "feeder/mv_oberrhein-study.json")
    scores, digest = _read(directory, "feeder/scores.json")
    if meta["case"] != "mv_oberrhein" or meta["solver_settings"]["algorithm"] != "nr":
        raise ValueError("Expected the public balanced Oberrhein feeder and AC power flow")
    rows = []
    local = scores["mv_oberrhein"]["mv_oberrhein"]
    for target, result in local.items():
        for key, label in (("corrected", "GNN with grid-wide context"), ("local_gnn", "Local GNN"),
                           ("radial", "Radial power-flow approximation")):
            m = result[key]
            row = _row(target.title(), key, label, m["true_positives"], m["false_positives"], m["false_negatives"],
                       result["entities"], m["positives"], mae=m["mae"],
                       unit="pu" if target == "voltage" else "percentage points of rated current")
            if row["tn"] != m["true_negatives"]:
                raise ValueError("Feeder confusion counts disagree with total equipment observations")
            rows.append(row)
    rules = meta["criteria"]
    accepted = sum(r["solver_converged"] for r in meta["scenario_inputs"])
    study = dict(id="balanced_feeder", title="Balanced feeder holdout", case=CASE_320,
                 solver=_solver(meta["pandapower"]),
                 criteria=f"Voltage violates the band when {rules['voltage']}. Thermal violation occurs when {rules['thermal']}.",
                 scope="Complete random operating points on the same fixed radial feeder. Each test case contributes "
                       "bus voltage and rated branch loading observations.",
                 guide="GNN/AC_BENCHMARK.md", executed_at=meta["executed_at"], report_sha256=digest,
                 source_hashes={"case": meta["source_case_sha256"], "study": study_digest},
                 coverage=dict(accepted=accepted, attempted=meta["requested_scenarios"],
                               test_cases=local["voltage"]["scenarios"]), rows=rows)
    return study


def _annual(directory: Path, held_out: dict) -> dict:
    report, digest = _read(directory, "feeder/chronological-2019.json")
    if (report["training_study_sha256"] != held_out["source_hashes"]["study"]
            or report["source_case_sha256"] != held_out["source_hashes"]["case"]
            or report["source_case"] != "mv_oberrhein" or report["solver_settings"]["algorithm"] != "nr"):
        raise ValueError("Hourly profile evidence and feeder training metadata disagree")
    if (report["calendar_hours"] != report["attempted_ac_hours"] + len(report["missing_inputs"])
            or report["attempted_ac_hours"] != report["accepted_ac_hours"] + len(report["rejected_ac_hours"])):
        raise ValueError("Hourly attempt and acceptance counts do not reconcile")
    rows, monthly = [], []
    for target, results in report["results"].items():
        all_hours = results["all"]
        for key, label in (("gnn_point", "GNN point prediction"), ("radial", "Radial power-flow approximation"),
                           ("gnn_review_band", "GNN review band")):
            m = all_hours["screens"][key]
            rows.append(_row(target.title(), key, label, m["tp"], m["fp"], m["fn"], all_hours["entities"],
                             all_hours["positive_entities"], mae=m.get("mae"), unit=report["error_units"][target]))
        for month in range(1, 13):
            period = f"{report['year_utc']}-{month:02}"
            group = results[period]
            m = group["screens"]["gnn_point"]
            point = _row(target.title(), "gnn_point", "GNN point prediction", m["tp"], m["fp"], m["fn"],
                         group["entities"], group["positive_entities"])
            monthly.append(dict(month=period, hours=group["hours"],
                                **{k: point[k] for k in ("target", "tp", "fp", "fn", "observations", "actual", "precision", "recall")}))
        month_rows = [p for p in monthly if p["target"] == target.title()]
        annual = next(r for r in rows if r["target"] == target.title() and r["method_id"] == "gnn_point")
        if (sum(p["hours"] for p in month_rows) != report["accepted_ac_hours"]
                or any(sum(p[key] for p in month_rows) != annual[key] for key in ("tp", "fp", "fn", "observations"))):
            raise ValueError("Monthly totals disagree with annual feeder results")
    return dict(id="annual_feeder", title="2019 hourly feeder replay", case=CASE_320,
                solver=_solver(report["version"]["pandapower"]), criteria=held_out["criteria"],
                scope="German national load and solar profiles drive a fixed public feeder. Qualifying hours use "
                      "simulated AC references. Hours missing PV capacity are excluded.",
                guide="GNN/CHRONOLOGICAL_FEEDER.md", executed_at=report["executed_at_utc"], report_sha256=digest,
                source_hashes={"case": report["source_case_sha256"], "profile": report["source_sha256"],
                               "voltage_model": report["model_sha256"]["voltage"], "thermal_model": report["model_sha256"]["thermal"]},
                coverage=dict(calendar_hours=report["calendar_hours"], missing_inputs=len(report["missing_inputs"]),
                              attempted=report["attempted_ac_hours"], accepted=report["accepted_ac_hours"],
                              test_cases=report["accepted_ac_hours"]), rows=rows, monthly=monthly)


def _phase(directory: Path) -> dict:
    report, digest = _read(directory, "phase/ieee13.json")
    meta = report["study"]
    rows = []
    for key, label in (("phase_gnn", "Phase GNN"), ("ridge", "Ridge regression"), ("nominal_snapshot", "Nominal snapshot")):
        m = report["test"][key]["all"]
        rows.append(_row("Voltage", key, label, m["true_positives"], m["false_positives"], m["false_negatives"],
                         m["observations"], m["low"] + m["high"], mae=m["mae_pu"], unit="pu"))
    versions = report["versions"]
    return dict(id="phase_voltage", title="Unbalanced phase voltage", case="IEEE 13-node distribution feeder",
                solver=f"DSS-Python {versions['dss-python']} · DSS C-API {versions['dss-python-backend']}",
                criteria=meta["criteria"].replace("experiment only; violation", "Experimental distribution voltage violation"),
                scope="Regulators operate in the reference simulation. Held-out operating points use the same "
                      "41 phase nodes and source topology.",
                guide="GNN/UNBALANCED_FEEDER.md", executed_at=report["executed_at"], report_sha256=digest,
                source_hashes={name: meta["source_sha256"][name] for name in
                               ("IEEE13Nodeckt.dss", "IEEELineCodes.dss", "IEEE13Node_BusXY.csv")},
                coverage=dict(accepted=meta["converged_scenarios"],
                 test_cases=len(report["training"]["split_groups"]["test"]), phase_nodes=meta["inventory"]["phase_nodes"]),
                rows=rows)


def _stability(directory: Path) -> dict:
    report, digest = _read(directory, "dynamics/gnn-kundur-dynamics-refined.json")
    if report["simulation"]["converged"] is not True or len(report["recovery"]) != report["eligible_buses"]:
        raise ValueError("Dynamic reference must report converged recovery results for every eligible bus")
    mode = min(report["modes"], key=lambda m: m["damping_percent"])
    return dict(id="stability", title="Transient recovery and damping", case="Kundur two-area · 10 buses",
                solver=f"ANDES {report['versions']['andes']} · positive-sequence time-domain and eigenvalue analysis",
                criteria=f"Observe return to {report['threshold_pu']:.2f} pu after fault clearing and intact-equilibrium "
                         "modal damping from 0.2 to 2 Hz.",
                scope="One academic fault with the original topology restored. Results are direct simulator measurements. "
                      "A GNN was not trained on stability in this study.",
                guide="GNN/DYNAMICS.md", executed_at=report["executed_at_utc"], report_sha256=digest,
                source_hashes={"case": report["case_sha256"], "trace": report["trace_csv_sha256"]},
                coverage=dict(accepted=1, attempted=1, test_cases=1), rows=[],
                measurements=dict(monitored_buses=report["eligible_buses"], slowest_recovery_s=max(
                  bus["first_return_after_clear_s"] for bus in report["recovery"]),
                  minimum_damping_percent=mode["damping_percent"], mode_frequency_hz=mode["damped_hz"]))


def build_snapshot(directory: Path) -> dict:
    """Read the selected local reports and construct the public aggregate schema."""
    voltage = _voltage(directory)
    feeder = _feeder(directory)
    thermal = _thermal(directory, voltage)
    studies = [voltage, thermal, _residual(PROJECT / "demo/ieee/thermal", thermal), feeder, _annual(directory, feeder),
               _phase(directory), _stability(directory)]
    for study in studies:
        if not all(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                   for digest in [study["report_sha256"], *study["source_hashes"].values()]):
            raise ValueError(f"Missing or invalid evidence hash in {study['id']}")
    return {"schema_version": 1, "studies": studies}


def main() -> None:
    """Create or verify the reproducible public snapshot without changing study inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PROJECT / "runs/reference")
    parser.add_argument("--output", type=Path, default=SNAPSHOT_PATH)
    parser.add_argument("--check", action="store_true", help="compare the existing snapshot with the reports")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.reference.resolve()):
        parser.error("Choose an output outside the source report directory")
    try:
        data = (json.dumps(build_snapshot(args.reference), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if args.check:
            if args.output.read_bytes() != data:
                parser.exit(1, "Public snapshot differs from the reference reports.\n")
            print(f"Verified {args.output}")
            return
        if args.output.exists() and args.output.resolve() != SNAPSHOT_PATH.resolve():
            parser.error("Choose a new output path or the project's public snapshot location")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            temporary.write_bytes(data)
            temporary.chmod(0o644)
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Wrote {args.output}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Could not export public evidence: {exc}\n")


if __name__ == "__main__":
    main()
