"""Numeric checkpoint contract for the ACTIVSg2000 reference-voltage classifier."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch

from .activs_source import SOURCE_SHA256
from .gnn_clean import ResidualSAGE
from .model_artifact import FORMAT_VERSION, load_package, pack_state, read_state
from .output_files import new_output

TARGET = {"nominal_kv_exclusive_min": 100.0, "intact_limits_pu": [0.95, 1.05],
          "post_opening_limits_pu": [0.90, 1.05], "comparison_tolerance_pu": 1e-8}
PIPELINE = ("activs_source.py", "ieee_benchmark.py", "base_voltage_study.py")


def feature_hashes() -> dict[str, str]:
    """Fingerprint the feature constructors used by both fitting and scoring."""
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in PIPELINE}


def _restore(meta: dict[str, Any]) -> ResidualSAGE:
    from .base_voltage_study import ADDITIONAL
    from .ieee_benchmark import BUS_FEATURES
    cutoff = meta["validation_cutoff"]
    if (meta["architecture"] != "activsg2000_residual_sage_voltage_v1"
            or meta["source_case_sha256"] != SOURCE_SHA256 or meta["criteria"] != TARGET
            or meta["feature_names"] != BUS_FEATURES + ADDITIONAL
            or meta["feature_code_sha256"] != feature_hashes()
            or type(cutoff) not in (int, float) or not math.isfinite(cutoff) or not 0 <= cutoff <= 1):
        raise ValueError("ACTIVSg2000 checkpoint source, feature code, limits or cutoff are incompatible.")
    return ResidualSAGE(len(meta["feature_names"]), num_classes=2)


def save_model(path: Path, model: ResidualSAGE, selected: dict, study: dict) -> str:
    """Save the already-selected enhanced checkpoint and its pre-test decision rule."""
    meta = {"format_version": FORMAT_VERSION, "architecture": "activsg2000_residual_sage_voltage_v1",
            "source_case_sha256": SOURCE_SHA256, "criteria": TARGET, "feature_names": selected["features"],
            "feature_code_sha256": feature_hashes(), "training_code_sha256": {
                "gnn_clean.py": hashlib.sha256(Path(__file__).with_name("gnn_clean.py").read_bytes()).hexdigest()},
            "validation_cutoff": selected["validation_cutoff"], "training_seed": study["seed"],
            "training_groups": study["split_groups"], "best_epoch": selected["best_epoch"],
            "epochs": study["epochs"], "selection": study["selection"], "torch": str(torch.__version__)}
    _restore(meta)
    data = pack_state(model, meta)
    with new_output(path) as temporary:
        temporary.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_model(path: Path) -> tuple[ResidualSAGE, dict]:
    """Restore finite numeric weights for the sole allowlisted input/architecture contract."""
    data = load_package(path)
    model, meta = read_state(data, _restore)
    if not (model.feature_scale > 0).all():
        raise ValueError("Normalization scales must be strictly positive.")
    meta["artifact_sha256"] = hashlib.sha256(data).hexdigest()
    return model, meta
