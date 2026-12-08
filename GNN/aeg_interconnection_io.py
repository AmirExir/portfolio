"""Hourly inputs and portable outputs for AEGLab interconnection planning."""
from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from hashlib import sha256
from numbers import Integral, Real


PROFILE_COLUMNS = ("hour", "background_factor", "project_fraction")
MAX_HOURS = 8784
MAX_PROFILE_BYTES = 2 * 1024**2


def validate_profile(profile: Sequence[Mapping]) -> list[dict]:
    """Normalize contiguous one-hour intervals and validate their independent load multipliers."""
    if not isinstance(profile, (list, tuple)) or not 1 <= len(profile) <= MAX_HOURS:
        raise ValueError(f"Provide 1 to {MAX_HOURS} consecutive hourly records.")
    normalized = []
    for hour, row in enumerate(profile, start=1):
        if not isinstance(row, Mapping) or set(row) != set(PROFILE_COLUMNS):
            raise ValueError(f"Hour {hour} must specify hour, background_factor and project_fraction.")
        if isinstance(row["hour"], bool) or not isinstance(row["hour"], Integral) or row["hour"] != hour:
            raise ValueError(f"Expected hour {hour}. Hours must start at 1 and be consecutive.")
        for key in PROFILE_COLUMNS[1:]:
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"Hour {hour} has an invalid {key}. Supply a finite number.")
        if row["background_factor"] < 0 or not 0 <= row["project_fraction"] <= 1:
            raise ValueError(f"Hour {hour} requires background_factor ≥ 0 and project_fraction between 0 and 1.")
        normalized.append(dict(hour=hour, background_factor=float(row["background_factor"]),
                               project_fraction=float(row["project_fraction"])))
    return normalized


def read_profile_csv(data: bytes) -> list[dict]:
    """Read a bounded UTF-8 CSV with one-based sequential hour and two numeric factors."""
    if not 0 < len(data) <= MAX_PROFILE_BYTES:
        raise ValueError("Supply a nonempty hourly profile CSV up to 2 MiB.")
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if sorted(reader.fieldnames or ()) != sorted(PROFILE_COLUMNS):
            raise ValueError("CSV columns must be hour, background_factor, project_fraction (once each).")
        rows = []
        for row in reader:
            if len(rows) >= MAX_HOURS:
                raise ValueError(f"The profile exceeds {MAX_HOURS} hours.")
            if None in row or None in row.values():
                raise ValueError(f"Wrong number of fields on CSV line {reader.line_num}.")
            try:
                rows.append(dict(hour=int(row["hour"]), background_factor=float(row["background_factor"]),
                                 project_fraction=float(row["project_fraction"])))
            except ValueError as exc:
                raise ValueError(f"Invalid hour or multiplier on CSV line {reader.line_num}.") from exc
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValueError("The profile must be a valid UTF-8 CSV file.") from exc
    return validate_profile(rows)


def demo_profile() -> list[dict]:
    """Return six illustrative hourly demands for demonstrating ramp-up and relief."""
    return [dict(hour=hour, background_factor=background, project_fraction=project)
            for hour, (background, project) in enumerate(
                [(0.80, 0.25), (0.85, 0.50), (0.90, 0.75), (1.00, 1.00),
                 (0.95, 0.75), (0.85, 0.25)], start=1)]


def texas_year_profile() -> list[dict]:
    """Generate a reproducible synthetic sensitivity sweep across 8,760 distinct hourly inputs."""
    hours = 8760
    return [dict(hour=i + 1, background_factor=1 + 0.015 * math.sin(2 * math.pi * i / hours),
                 project_fraction=0.75 + 0.25 * i / (hours - 1)) for i in range(hours)]


def report_csv(report: dict) -> bytes:
    """Export each hour and outage with schedule, input identity, settings and provenance."""
    metadata = report["metadata"]
    profile = metadata["profile"]
    identity = {k: v for k, v in metadata.items() if k != "profile"}
    identity["profile_sha256"] = sha256(json.dumps(profile, sort_keys=True, allow_nan=False).encode()).hexdigest()
    schedule = {row["hour"]: row for row in report["schedule"]}
    output = io.StringIO(newline="")
    writer = None
    for row in report["rows"]:
        common = schedule[row["hour"]]
        record = {**row, "common_served_mw": common["verified_served_mw"],
                  "common_curtailment_mw": common["curtailment_mw"], "common_status": common["status"],
                  **{key: identity[key] for key in ("case_id", "source_sha256", "bus_id", "power_factor",
                                                    "peak_mw", "profile_sha256")}}
        # Full metadata (including overlays, ratings and solver versions) is independent
        # of the hour. Store it once to keep large hourly exports practical.
        record["study_metadata_json"] = json.dumps(identity, sort_keys=True, allow_nan=False) if writer is None else ""
        if writer is None:
            writer = csv.DictWriter(output, fieldnames=list(record), lineterminator="\n")
            writer.writeheader()
        writer.writerow({key: json.dumps(value, allow_nan=False) if isinstance(value, (list, dict)) else value
                         for key, value in record.items()})
    return output.getvalue().encode()


def storage_requirement(report: dict) -> dict:
    """Size ideal AC-terminal discharge to supply the verified relief schedule at the project PF."""
    schedule = report["schedule"]
    relief = [row["curtailment_mw"] for row in schedule]
    if not relief or any(value is None for value in relief):
        return dict(status="Unresolved", peak_mw=None, peak_mva=None, energy_mwh=None,
                    reason="A common verified operating point is missing for one or more hours.")
    peak = max(relief)
    return dict(status="Calculated", peak_mw=peak, peak_mva=peak / report["metadata"]["power_factor"],
                energy_mwh=math.fsum(relief),
                reason="Co-located inverter supplies the curtailed MW and corresponding Mvar each hour. "
                       "Energy is usable AC discharge over this horizon, starting full with no recharge. "
                       "Battery losses, reserve and nameplate sizing require separate assumptions.")


def scenario_costs(report: dict, *, flex_usd_per_mwh: float | None = None,
                   storage_installed_usd: float | None = None, stored_energy_usd_per_mwh: float | None = None,
                   upgrade_report: dict | None = None, upgrade_installed_usd: float | None = None) -> list[dict]:
    """Estimate explicit one-time and modeled-hour costs from user quotes and verified schedules."""
    for price in (flex_usd_per_mwh, storage_installed_usd, stored_energy_usd_per_mwh, upgrade_installed_usd):
        if price is not None and (isinstance(price, bool) or not isinstance(price, Real)
                                  or not math.isfinite(price) or price < 0):
            raise ValueError("Each optional cost must be a finite nonnegative amount in its stated units.")
    if upgrade_report is not None and (
            "rating_sensitivity" not in upgrade_report["metadata"] or
            upgrade_report["metadata"].get("parent_study_started_utc") != report["metadata"]["started_utc"]):
        raise ValueError("The uprating comparison must come from this interconnection study.")

    def option(label: str, curtailed: float | None, discharge: float | None, installed: float | None,
               energy: float | None, price: float | None) -> dict:
        variable = 0.0 if energy == 0 else energy * price if energy is not None and price is not None else None
        total = installed + variable if installed is not None and variable is not None else None
        status = ("No verified schedule" if energy is None else
                  "Supply cost assumptions" if total is None else "Estimated")
        return dict(option=label, status=status, curtailed_mwh=curtailed, discharged_mwh=discharge,
                    installed_usd=installed, energy_or_flex_usd=variable, modeled_horizon_total_usd=total)

    relief = storage_requirement(report)["energy_mwh"]
    options = [option("Flexible load", relief, 0.0, 0.0, relief, flex_usd_per_mwh),
               option("Storage supplies full project", 0.0 if relief is not None else None, relief,
                      storage_installed_usd, relief, stored_energy_usd_per_mwh)]
    if upgrade_report is not None:
        residual = storage_requirement(upgrade_report)["energy_mwh"]
        options.append(option("Assumed uprating plus residual flexibility", residual, 0.0,
                              upgrade_installed_usd, residual, flex_usd_per_mwh))
    return options
