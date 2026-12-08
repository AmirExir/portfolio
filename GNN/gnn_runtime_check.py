"""Run the packaged synthetic Texas voltage GNN on a specified PyTorch device."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .gnn_device import checked_device, execution_device


def verify_runtime(device: str) -> dict[str, object]:
    """Run a real checkpoint and check accelerator scores and alerts against CPU inference."""
    backend = checked_device(device)
    from .activs_geography import DEMO_CASE
    from .activs_model import TARGET, load_model
    from .activs_source import load_activs
    from .predict_activs import decision, voltage_scores

    base, source = load_activs(DEMO_CASE)
    model, contract = load_model(DEMO_CASE.with_name("activsg2000-prior-voltage.gmodel"))
    scores, _, kv = voltage_scores(model.to(backend).eval(), base, base, 1.0, False, backend)
    actual_device = next(model.parameters()).device
    if actual_device.type != backend.type:
        raise RuntimeError(f"Model ran on {actual_device} after requesting {backend}.")
    monitored = kv > TARGET["nominal_kv_exclusive_min"]
    scores = scores[monitored]
    if not len(scores):
        raise RuntimeError("The public case has no monitored buses.")
    if not np.isfinite(scores).all():
        raise RuntimeError(f"Non-finite GNN scores on {actual_device}.")
    flags = decision(scores, contract["validation_cutoff"])
    report = {"runtime": execution_device(actual_device), "case": "ACTIVSg2000 intact base dispatch",
              "case_sha256": source["case_sha256"], "model_sha256": contract["artifact_sha256"],
              "monitored_buses": len(scores), "predicted_voltage_alerts": int(flags.sum())}
    if backend.type != "cpu":
        cpu = torch.device("cpu")
        reference, _, _ = voltage_scores(model.to(cpu), base, base, 1.0, False, cpu)
        reference = reference[monitored]
        max_delta = float(np.max(np.abs(scores - reference)))
        differences = int(np.count_nonzero(flags != decision(reference, contract["validation_cutoff"])))
        # Absolute tolerance is on the classifier's 0..1 output score, independent of MW or pu.
        tolerance = 1e-5
        if not np.isfinite(max_delta) or max_delta > tolerance or differences:
            raise RuntimeError(f"CPU comparison failed on {actual_device}. Maximum score difference {max_delta:.6g} "
                               f"(tolerance {tolerance:g}), {differences} differing alert decisions.")
        report["cpu_comparison"] = {"max_absolute_score_difference": max_delta, "tolerance": tolerance,
                                    "differing_alerts": differences}
    return report


def main() -> None:
    """Print local device evidence, returning a failure exit status for an unusable backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), required=True)
    args = parser.parse_args()
    try:
        report = verify_runtime(args.device)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"AEGLab runtime check failed. {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
