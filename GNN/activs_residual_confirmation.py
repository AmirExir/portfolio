"""Replay frozen transmission screens against independent balanced AC solutions."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandapower
import torch
from torch_geometric.data import Data

from .activs_residual_data import loading_percent, scheduled_inputs, terminal_targets
from .activs_residual_metrics import alarm_metrics, score_terminals
from .activs_source import SOURCE_SHA256
from .activs_thermal_features import FEATURES, THERMAL_TARGET, ThermalStudyCase
from .activs_thermal_probe import solve
from .activs_thermal_residual import load_residual, predict_terminals
from .entity_history import graph_scores
from .model_artifact import load_package, read_state
from .output_files import new_output
from .predict_activs_thermal import restore_thermal

DEMO = Path(__file__).resolve().parent / "demo" / "ieee"
FRESH_SEED = 12072601
BOOTSTRAP_SEED = 2861


def paired_error_interval(error_delta: np.ndarray) -> dict:
    """Bootstrap independent dispatches, keeping all branches of each dispatch together."""
    delta = np.asarray(error_delta, dtype=float)
    if delta.ndim != 1 or not delta.size or not np.isfinite(delta).all():
        raise ValueError("Expected one finite difference of mean absolute errors per accepted dispatch.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = rng.choice(delta, size=(4000, len(delta)), replace=True).mean(axis=1)
    return {"mean_dc_minus_residual_mae_pp": float(delta.mean()), "group_bootstrap_draws": 4000,
            "seed": BOOTSTRAP_SEED, "percentile_95_interval_pp": np.quantile(means, [0.025, 0.975]).tolist()}


def _cohort_results(samples: list[tuple], ratings: np.ndarray, residual_cutoff: float, legacy: dict) -> dict:
    if not samples:
        return {"accepted": 0, "metrics": None}
    actual, prior, prediction, classifier = (np.stack(column) for column in zip(*samples))
    ac = loading_percent(actual, ratings)
    dc = loading_percent(prior, ratings)
    residual = loading_percent(prediction, ratings)
    limit = THERMAL_TARGET["limit_percent"] + THERMAL_TARGET["tolerance_percentage_points"]
    score_cut = legacy["validation_cutoff"]
    # Every series resistance in this particular source case is positive. Retain
    # signed estimates so an apparent active-power gain remains visible.
    loss = {}
    for name, pq in (("ac", actual), ("dc", prior), ("residual", prediction)):
        mw = pq[..., 0] + pq[..., 2]
        loss[name] = {"minimum_terminal_sum_mw": float(mw.min()),
                      "branches_below_minus_0_01_mw": int(np.count_nonzero(mw < -0.01))}
    return {"accepted": len(samples),
            "dc": score_terminals(actual, prior, ratings, legacy["dc_validation_cutoff_percent"]),
            "residual": score_terminals(actual, prediction, ratings, residual_cutoff),
            "previous_classifier": alarm_metrics(ac > limit, classifier, classifier >= score_cut),
            "passive_branch_real_loss_check": loss,
            "paired_loading_error": paired_error_interval((np.abs(dc - ac) - np.abs(residual - ac)).mean(axis=1))}


def _plot_loading(samples: list[tuple], ratings: np.ndarray, results: dict, output: Path) -> None:
    """Show the same near-limit branch observations and 100% decision boundary for both estimators."""
    import matplotlib.pyplot as plt

    arrays = [loading_percent(np.stack([row[i] for row in samples]), ratings).ravel() for i in range(3)]
    ac, dc, residual = arrays
    keep = np.maximum.reduce(arrays) >= 90
    low = np.floor(min(a[keep].min() for a in arrays) / 5) * 5
    high = np.ceil(max(a[keep].max() for a in arrays) / 5) * 5
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9), sharex=True, sharey=True, layout="constrained")
    for ax, prediction, name, key in zip(axes, (dc, residual), ("Base AC + incremental DC", "Residual GraphSAGE"),
                                         ("dc", "residual"), strict=True):
        alarms = results[key]["fixed_100"]
        threshold = 100 + THERMAL_TARGET["tolerance_percentage_points"]
        errors = keep & ((ac > threshold) != (prediction > threshold))
        ax.plot([low, high], [low, high], color="#7f8a97", linewidth=0.8)
        ax.axhline(100, color="#596570", linestyle="--", linewidth=0.85)
        ax.axvline(100, color="#596570", linestyle="--", linewidth=0.85)
        ax.scatter(ac[keep], prediction[keep], s=15, color="#286280", alpha=0.48, edgecolors="none")
        ax.scatter(ac[errors], prediction[errors], s=38, marker="x", color="#b44829", linewidth=1.2)
        ax.set(xlim=(low, high), ylim=(low, high), aspect="equal", xlabel="AC loading (% of rate A)")
        ax.set_title(f"{name}\n{alarms['tp']} detected · {alarms['fp']} false · {alarms['fn']} missed", fontsize=10)
    axes[0].set_ylabel("Estimated loading (% of rate A)")
    fig.suptitle("Transmission branch loading on the 73 held-out dispatches", fontsize=13)
    fig.supxlabel("Shown when AC or either estimate reaches 90%. Crosses mark errors at the 100% threshold.",
                  fontsize=9)
    try:
        with new_output(output) as tmp:
            fig.savefig(tmp, format="png", dpi=155)
    finally:
        plt.close(fig)


def confirm(case: Path, checkpoint: Path, classifier: Path, panel: str, figure: Path | None = None) -> dict:
    """Score fixed historical or fresh operating points before running their reference AC solves."""
    if panel not in {"original", "fresh"} or (figure is not None and panel != "original"):
        raise ValueError("Choose original or fresh. A comparison figure is available for the original holdout.")
    legacy_payload = load_package(classifier)
    previous, legacy = read_state(legacy_payload, restore_thermal)
    residual_payload = load_package(checkpoint)
    residual, contract = load_residual(residual_payload, device="cpu")
    if legacy["split_ids"] != contract["split_ids"] or legacy["seed"] != contract["seed"]:
        raise ValueError("Paired comparison requires identical archived group partitions and seed.")
    if FRESH_SEED == contract["seed"]:
        raise ValueError("The fresh confirmation seed overlaps the training generator.")
    study = ThermalStudyCase(case)
    branches = study.branches()
    ratings = branches.source_rate_a_mva.to_numpy()
    branch_rows = branches.matpower_branch_row_1based.to_numpy()
    seed = legacy["seed"] if panel == "original" else FRESH_SEED
    historical = [int(name.split("-")[1]) for name in legacy["split_ids"]["test"]]
    samples = {"original_test": []} if panel == "original" else {"fresh_natural": [], "fresh_high_demand": []}
    statuses: dict[str, Counter] = {name: Counter() for name in samples}
    attempts = []
    # Historical indices are the exact checkpoint partition. Fresh indices are contiguous.
    # Select supplemental draws by their scheduled demand before observing convergence or flow.
    indices = historical if panel == "original" else range(2000)
    for index in indices:
        x, prior, net, p, record = scheduled_inputs(study, seed, index)
        cohort = "original_test"
        if panel == "fresh":
            cohort = "fresh_natural" if index < 96 else "fresh_high_demand"
            if index >= 96 and record["system_load_scale"] < 1.08:
                continue
        pred = predict_terminals(residual, x, study.edges, prior, ratings, branch_rows=branch_rows)
        graph = Data(x=torch.from_numpy(x[:, :len(FEATURES)].copy()), edge_index=study.edges,
                     scenario_id=f"intact-{index:06d}")
        score = graph_scores(previous, graph)[:, 1]
        solve(net, study.units, p, record)
        status = record["status"]
        statuses[cohort][status] += 1
        attempts.append({"index": index, "cohort": cohort, "scale": record["system_load_scale"], "status": status})
        if status == "accepted":
            samples[cohort].append((terminal_targets(study, net, record), prior, pred, score))
        elif panel == "original":
            raise ValueError(f"Previously accepted test group {index} failed independent AC replay: {status}")
        if len(attempts) % 16 == 0:
            print(f"Verified {len(attempts)} {panel} schedules.", flush=True)
        if panel == "fresh" and statuses["fresh_high_demand"].total() == 32:
            break
    if panel == "fresh" and len(attempts) != 128:
        raise ValueError("Did not obtain the prespecified 96 ordinary and 32 high-demand schedules.")
    cohorts = {key: {"statuses": dict(statuses[key]),
                     **_cohort_results(rows, ratings, contract["validation_cutoff_percent"], legacy)}
               for key, rows in samples.items()}
    if figure is not None:
        _plot_loading(samples["original_test"], ratings, cohorts["original_test"], figure)
    return {"case_sha256": SOURCE_SHA256, "residual_sha256": sha256(residual_payload).hexdigest(),
            "legacy_classifier_sha256": sha256(legacy_payload).hexdigest(),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(), "panel": panel, "seed": seed,
            "condition": "intact; fixed source commitment, unit taps and source continuous rate A",
            "solver": f"pandapower {pandapower.__version__}, Newton-Raphson with Q limits and distributed MW balance",
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__}, "device": "cpu",
            "confirmation_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "review_thresholds": {"residual_percent": contract["validation_cutoff_percent"],
                                  "dc_percent": legacy["dc_validation_cutoff_percent"],
                                  "classifier_score": legacy["validation_cutoff"]},
            "cohorts": cohorts, "attempts": attempts}


def main() -> None:
    """Write a new frozen-model comparison and its prespecified scenario identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("original", "fresh"), required=True)
    parser.add_argument("--case", type=Path, default=DEMO / "case_ACTIVSg2000.m")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, default=DEMO / "thermal" / "activsg2000-thermal.gmodel")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, help="New PNG for the original held-out panel")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.figure is not None:
        if args.figure.resolve() == args.output.resolve() or args.figure.exists() or args.panel != "original":
            parser.error("--figure requires a separate new file and --panel original")
        args.figure.parent.mkdir(parents=True, exist_ok=True)
    with new_output(args.output) as path:
        result = confirm(args.case, args.checkpoint, args.classifier, args.panel, args.figure)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
