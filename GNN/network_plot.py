"""Convert GNN screening results to attributes for the shared interactive network drawing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .network_drawing import AC_BUS_COLORS, DECISIONS, KV_COLORS, network_figure


def screen_values(rows: pd.DataFrame, kind: str, case_hash: str) -> tuple[str, pd.DataFrame]:
    """Derive diagram attributes from one screen and honor its reference-solve status."""
    if rows.empty or set(rows.source_case_sha256) != {case_hash}:
        raise ValueError("The screen results do not match the displayed source case.")
    if kind == "transmission_voltage":
        keys = rows.source_bus_id.astype(int)
        prediction = rows.predicted_voltage_violation
        verified = set(rows.verification_status) == {"solved_within_study_acceptance"}
        measurements = {"GNN score": rows.uncalibrated_violation_score}
        if verified:
            actual = rows.verified_voltage_violation
            measurements["AC voltage (pu)"] = rows.verified_voltage_pu
    elif kind == "transmission_thermal":
        keys = "branch:" + rows.matpower_branch_row_1based.astype(str)
        prediction = rows.gnn_alarm
        verified = set(rows.verification_status) == {"accepted"}
        measurements = {"DC loading (% rating A)": rows.dc_estimated_loading_percent,
                        "DC physical alert": rows.dc_physical_alarm}
        if "predicted_loading_percent" in rows:
            measurements.update({"GNN loading (% rating A)": rows.predicted_loading_percent,
                                 "GNN from (MW)": rows.predicted_p_from_mw, "GNN from (Mvar)": rows.predicted_q_from_mvar,
                                 "GNN to (MW)": rows.predicted_p_to_mw, "GNN to (Mvar)": rows.predicted_q_to_mvar})
        else:
            measurements.update({"GNN score": rows.uncalibrated_gnn_violation_score,
                                 "DC validation alert": rows.dc_validation_alarm})
        if verified:
            actual = rows.verified_ac_thermal_violation
            measurements["AC loading (% rating A)"] = rows.verified_ac_loading_percent
            measurements["AC max terminal MVA"] = rows.source_rate_a_mva * rows.verified_ac_loading_percent / 100
    elif kind in ("feeder_voltage", "feeder_thermal"):
        voltage = kind == "feeder_voltage"
        keys = rows.entity_id.str.removeprefix("bus:").astype(int) if voltage else rows.entity_id
        prediction = rows.point_violation
        verified = rows.ac_verified.eq(True).all()
        metric, desc = ("vm_pu", "voltage (pu)") if voltage else ("loading_percent", "loading (% rated current)")
        measurements = {f"GNN {desc}": rows[f"predicted_{metric}"]}
        measurements["Band intersects violation"] = rows.review_band_intersects_violation
        measurements["Flagged before AC solve"] = rows.pre_solve_requires_ac_review
        if verified:
            actual = rows.ac_violation
            measurements[f"AC {desc}"] = rows[f"ac_{metric}"]
    else:
        raise ValueError("Unknown network screen.")
    if keys.duplicated().any() or prediction.isna().any():
        raise ValueError("The screen contains duplicate equipment IDs or incomplete decisions.")
    flag = prediction.to_numpy(dtype=bool)
    if verified:
        if actual.isna().any():
            raise ValueError("The accepted reference has missing decisions.")
        truth = actual.to_numpy(dtype=bool)
        decisions = np.select([flag & truth, ~flag & truth, flag & ~truth],
                              ["Detected violation", "Missed violation", "False alert"], default="In range")
    else:
        decisions = np.where(flag, "GNN alert", "No GNN alert")
    result = pd.DataFrame({k: v.to_numpy() for k, v in measurements.items()}, index=keys.to_numpy())
    result["Screen"] = decisions
    return ("bus_id" if kind.endswith("voltage") else "branch_id"), result
