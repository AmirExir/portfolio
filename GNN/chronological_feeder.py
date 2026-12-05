"""Evaluate frozen Oberrhein screens on a year of published hourly German load and solar."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .ac_benchmark import SOLVER_SETTINGS, solve_operating_point, violation_mask
from .output_files import new_output
from .public_feeder import input_graphs, load_public_feeder
from .residual_screen import interval_flags, load_screen, predict_values


CASE = "mv_oberrhein"
SOURCE_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
SOURCE_HASH = "6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8"
LOAD = "DE_load_actual_entsoe_transparency"
SOLAR = "DE_solar_generation_actual"
CAPACITY = "DE_solar_capacity"


def profile_factors(raw: pd.DataFrame, year: int) -> tuple[pd.DataFrame, float]:
    """Normalize demand by the prior year's observed peak and PV by same-hour capacity."""
    source = raw.set_index(pd.to_datetime(raw["utc_timestamp"], utc=True))
    if source.index.has_duplicates:
        raise ValueError("Duplicate profile timestamps.")
    def calendar(y: int) -> pd.DatetimeIndex:
        return pd.date_range(f"{y}-01-01", f"{y + 1}-01-01", freq="h", inclusive="left", tz="UTC")
    prior = source[LOAD].reindex(calendar(year - 1))
    if prior.isna().any() or not np.isfinite(prior).all() or (prior <= 0).any():
        raise ValueError("A complete preceding calendar year of positive demand MW is required.")
    peak = float(prior.max())
    frame = source[[LOAD, SOLAR, CAPACITY]].reindex(calendar(year))
    if np.isinf(frame.to_numpy(dtype=float)).any() or (frame[[LOAD, CAPACITY]] <= 0).any().any() or (frame[SOLAR] < 0).any():
        raise ValueError("Unexpected nonpositive capacity/load or negative solar production.")
    # Missing rows/fields are retained and counted; a night-time zero remains a measured zero.
    frame["load_factor"], frame["pv_factor"] = frame[LOAD] / peak, frame[SOLAR] / frame[CAPACITY]
    return frame, peak


def _increment(store: dict, label: str, truth: np.ndarray, values: dict[str, np.ndarray], mode: str,
               review: np.ndarray) -> None:
    actual = violation_mask(mode, truth)
    block = store.setdefault(label, {"hours": 0, "entities": 0, "positive_entities": 0, "screens": {}})
    block["hours"] += 1
    block["entities"] += len(truth)
    block["positive_entities"] += int(actual.sum())
    for method, prediction in values.items():
        flags = review if method == "gnn_review_band" else violation_mask(mode, prediction)
        counts = block["screens"].setdefault(method, {"tp": 0, "fp": 0, "fn": 0})
        counts["tp"] += int((flags & actual).sum())
        counts["fp"] += int((flags & ~actual).sum())
        counts["fn"] += int((~flags & actual).sum())
        if method != "gnn_review_band":
            errors = np.abs(truth - prediction)
            counts["sum_abs_error"] = counts.get("sum_abs_error", 0.0) + float(errors.sum())
            counts["max_abs_error"] = max(counts.get("max_abs_error", 0.0), float(errors.max()))


def run_year(source: Path, checkpoints: Path, year: int = 2019) -> dict:
    """Run a chronological, frozen-model comparison against verified AC bus voltages and currents."""
    started = perf_counter()
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("Profile file SHA-256 differs from the pinned OPSD 2020-10-06 hourly release.")
    factors, peak = profile_factors(pd.read_csv(BytesIO(raw), usecols=["utc_timestamp", LOAD, SOLAR, CAPACITY]), year)
    del raw
    feeder = load_public_feeder(CASE)
    technologies = feeder.net.sgen.type.value_counts(dropna=False).to_dict()
    if set(technologies) != {"PV"}:
        raise ValueError("This mapping requires all source static generators to be explicitly identified as PV.")
    modes = ("voltage", "thermal")
    loaded = {m: load_screen(checkpoints / f"{CASE}-{m}.gmodel") for m in modes}
    study_bytes = (checkpoints / f"{CASE}-study.json").read_bytes()
    study = json.loads(study_bytes)
    if (study["case"] != CASE or study["source_case_sha256"] != feeder.source_hash
            or any(meta["case"] != CASE or meta["mode"] != m or meta["source_case_sha256"] != feeder.source_hash
                   for m, (_, meta) in loaded.items())):
        raise ValueError("Checkpoint or training metadata differs from the expected source case or target.")
    sampled = pd.DataFrame(study["scenario_inputs"]).set_index("id", verify_integrity=True)
    limits = {}
    grouped = {m: {} for m in modes}
    for m, (screen, _) in loaded.items():
        observed = sampled.loc[screen.report["splits"]["train"]]
        limits[m] = {name: [float(observed[col].min()), float(observed[col].max())]
                     for name, col in (("load", "system_load_scaling"), ("pv", "system_sgen_scaling"))}
    missing, rejected = [], []
    prediction_s = ac_s = 0.0
    for timestamp, sample in factors.iterrows():
        absent = [column for column in (LOAD, SOLAR, CAPACITY) if pd.isna(sample[column])]
        if absent:
            missing.append({"utc": timestamp.isoformat(), "fields": absent})
            continue
        scenario = timestamp.isoformat()
        # These scaling factors multiply each device's unchanged source P and Q.
        feeder.net.load["scaling"] = sample.load_factor
        feeder.net.sgen["scaling"] = sample.pv_factor
        tic = perf_counter()
        graphs = input_graphs(feeder, scenario)
        estimates = {}
        for m, (screen, _) in loaded.items():
            g = graphs[m]
            point = predict_values(screen, g.x, g.edge_index, g.physics_estimate, g.feature_names)
            estimates[m] = (point, g.physics_estimate.numpy(), interval_flags(point, screen.radius, m))
        prediction_s += perf_counter() - tic
        tic = perf_counter()
        try:
            references = solve_operating_point(feeder, scenario)
        except RuntimeError as exc:
            ac_s += perf_counter() - tic
            rejected.append({"utc": scenario, "reason": str(exc)})
            feeder = load_public_feeder(CASE)
            continue
        ac_s += perf_counter() - tic
        for m, ref in zip(modes, references, strict=True):
            point, radial, review = estimates[m]
            bounds = limits[m]
            within = bounds["load"][0] <= sample.load_factor <= bounds["load"][1] and bounds["pv"][0] <= sample.pv_factor <= bounds["pv"][1]
            for bucket in ("all", timestamp.strftime("%Y-%m"), "inside_training_factors" if within else "outside_training_factors"):
                _increment(grouped[m], bucket, ref, {"gnn_point": point, "radial": radial, "gnn_review_band": point}, m, review)
        if timestamp.hour == 0 and timestamp.day == 1:
            print(f"Processing {timestamp:%Y-%m}", flush=True)
    for blocks in grouped.values():
        for block in blocks.values():
            for counts in block["screens"].values():
                if "sum_abs_error" in counts:
                    counts["mae"] = counts.pop("sum_abs_error") / block["entities"]
                tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
                counts["precision"] = tp / (tp + fp) if tp + fp else None
                counts["recall"] = tp / (tp + fn) if tp + fn else None
    return {
        "schema_version": 1, "executed_at_utc": datetime.now(timezone.utc).isoformat(), "source_url": SOURCE_URL,
        "source_sha256": SOURCE_HASH, "release": "Open Power System Data, Time series 2020-10-06",
        "columns_mw": [LOAD, SOLAR, CAPACITY], "year_utc": year, "normalization_year": year - 1,
        "normalization_peak_demand_mw": peak, "first_hour_utc": factors.index[0].isoformat(),
        "last_hour_utc": factors.index[-1].isoformat(), "calendar_hours": len(factors), "missing_inputs": missing,
        "attempted_ac_hours": len(factors) - len(missing), "rejected_ac_hours": rejected,
        "accepted_ac_hours": len(factors) - len(missing) - len(rejected),
        "observed_factors_complete_hours": factors.dropna()[["load_factor", "pv_factor"]].agg(["min", "max"]).to_dict(),
        "mapping": "Each source load P/Q times German load MW / prior-year peak MW. Each source PV P/Q times German PV MW / same-hour capacity MW. Fixed equipment, taps and topology; synchronized equipment within each class. No clipping or imputation.",
        "source_case": CASE, "source_case_sha256": feeder.source_hash, "technology_counts": technologies,
        "source_loads": len(feeder.net.load), "nominal_load_mw_mvar": feeder.base_pq["load"].sum(axis=0).tolist(),
        "nominal_sgen_mw_mvar": feeder.base_pq["sgen"].sum(axis=0).tolist(), "solver_settings": SOLVER_SETTINGS,
        "model_sha256": {m: meta["artifact_sha256"] for m, (_, meta) in loaded.items()},
        "training_study_sha256": hashlib.sha256(study_bytes).hexdigest(), "realized_training_factor_range": limits,
        "review_band_radius": {m: screen.radius for m, (screen, _) in loaded.items()},
        "features_and_inference_seconds": prediction_s, "ac_solve_and_check_seconds": ac_s,
        "elapsed_seconds": perf_counter() - started, "torch_threads": torch.get_num_threads(),
        "version": {name: version(name) for name in ("torch", "torch-geometric", "numpy", "pandapower", "pandas")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results": grouped, "error_units": {"voltage": "pu", "thermal": "percentage points of rated current"},
        "limitations": "Regional measured shapes drive an anonymous generic grid. Engineering labels are hourly AC snapshots, not field telemetry. Relative factor coverage does not establish spatial or temporal calibration coverage.",
    }


def main() -> None:
    """Write the independent chronological qualification to a new JSON path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-csv", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with new_output(args.output) as temp:
        report = run_year(args.profile_csv, args.checkpoints)
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{report['accepted_ac_hours']} verified hourly cases written to {args.output}")


if __name__ == "__main__":
    main()
