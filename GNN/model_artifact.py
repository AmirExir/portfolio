"""Versioned model packages using JSON and fixed-shape numeric tensors."""
from __future__ import annotations

from io import BytesIO
import json
import re
from pathlib import Path
from typing import Any, Callable
import zipfile

import numpy as np
import torch
from torch import nn

if __package__:
    from .data_pipeline import CLASS_COUNTS
    from .gnn_clean import ARCHITECTURES
    from .entity_history import WEIGHTS
else:
    from data_pipeline import CLASS_COUNTS
    from gnn_clean import ARCHITECTURES
    from entity_history import WEIGHTS


FORMAT_VERSION = 1
MAX_PACKAGE_BYTES = 16 * 1024 * 1024


def package_model(model: nn.Module, report: dict[str, Any], mode: str) -> bytes:
    """Package the validation-selected checkpoint with its input and class contract."""
    features = report["feature_names"]
    settings = report["settings"]
    manifest = report.get("study_manifest")
    if not report.get("source_hashes") or report.get("graph_contract_id") not in (
            "raw_physical_v1", "paired_demo_v2", "legacy_demo_v1", "source_csv_v1"):
        raise ValueError("Model export requires a CSV dataset with recorded source hashes.")
    metadata = {
        "format_version": FORMAT_VERSION, "mode": mode, "architecture": settings["model"],
        "use_relu": settings["use_relu"], "feature_names": features,
        "class_count": CLASS_COUNTS[mode], "best_epoch": report["best_epoch"],
        "graph_contract_id": report["graph_contract_id"],
        "trained_at": report["created_at"], "versions": report["versions"],
        "training_source_hashes": report["source_hashes"], "data_kind": "source_preprocessed",
    }
    if manifest:
        if manifest.get("data_kind") != "raw_physical" or manifest.get("schema_version") != 1:
            raise ValueError("Model export supports the raw_physical v1 study contract.")
        # Only conditions actually seen by this model enter its compatibility check.
        studies = [manifest["scenarios"][scenario] for scenario in report["splits"]["train"]]
        conditions = sorted({(study["source_case_sha256"], study["condition"], study["rating_basis"])
                             for study in studies})
        metadata.update(data_kind="raw_physical", dataset_id=manifest["dataset_id"],
                        training_manifest_sha256=manifest["manifest_sha256"],
                        units=manifest["units"], class_thresholds=manifest["class_thresholds"][mode],
                        criteria_source=manifest["criteria_source"], training_conditions=conditions)
    if model.head.out_features != metadata["class_count"] or len(features) != model.feature_mean.numel():
        raise ValueError("Model dimensions disagree with the mode and feature contract.")
    if hasattr(model, "entity_history"):
        metadata.update(format_version=2, entity_history=model.entity_history)
    return pack_state(model, metadata)


def pack_state(model: nn.Module, metadata: dict[str, Any]) -> bytes:
    """Encode JSON and little-endian numeric weights for a known architecture."""
    result = BytesIO()
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(zipfile.ZipInfo("contract.json"), json.dumps(metadata, ensure_ascii=False, allow_nan=False))
        for name, parameter in model.state_dict().items():
            array = parameter.detach().cpu().numpy()
            if not np.isfinite(array).all():
                raise ValueError(f"Cannot export non-finite model parameter {name}.")
            archive.writestr(zipfile.ZipInfo(f"state/{name}"), array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    content = result.getvalue()
    if len(content) > MAX_PACKAGE_BYTES:
        raise ValueError("The model package exceeds the supported size.")
    return content


def _classifier(meta: dict[str, Any]) -> nn.Module:
    mode, name, features = meta["mode"], meta["architecture"], meta["feature_names"]
    if (mode not in CLASS_COUNTS or meta["class_count"] != CLASS_COUNTS[mode]
            or name not in ARCHITECTURES or type(meta["use_relu"]) is not bool
            or not isinstance(features, list) or not 0 < len(features) <= 256
            or any(not isinstance(f, str) or not f for f in features)
            or len(set(features)) != len(features)
            or meta["data_kind"] not in ("raw_physical", "source_preprocessed")
            or not isinstance(meta["training_source_hashes"], dict) or not meta["training_source_hashes"]):
        raise ValueError("Invalid model input or architecture contract.")
    representations = ("raw_physical_v1",) if meta["data_kind"] == "raw_physical" else (
        "paired_demo_v2", "legacy_demo_v1", "source_csv_v1")
    if meta["graph_contract_id"] not in representations:
        raise ValueError("Unsupported graph construction contract.")
    if meta["data_kind"] == "raw_physical":
        if not all(meta.get(key) for key in ("training_conditions", "units", "criteria_source", "class_thresholds")):
            raise ValueError("Missing raw study model contract.")
        if not all(isinstance(entry, list) and len(entry) == 3
                   and isinstance(entry[0], str) and re.fullmatch(r"[a-f0-9]{64}", entry[0])
                   and entry[1] in ("pre_contingency", "post_contingency")
                   and entry[2] in ("normal", "emergency") for entry in meta["training_conditions"]):
            raise ValueError("Invalid case, study condition or rating basis in the package.")
    model = ARCHITECTURES[name](len(features), num_classes=meta["class_count"], use_relu=meta["use_relu"])
    if meta["format_version"] == 2:
        blend = meta["entity_history"]
        counts = blend["counts"]
        if (type(blend["weight"]) not in (int, float) or blend["weight"] not in WEIGHTS
                or not isinstance(counts, dict) or not counts):
            raise ValueError("Invalid equipment history blend contract.")
        for key, values in counts.items():
            if (not isinstance(key, str) or not isinstance(values, list) or len(values) != meta["class_count"]
                    or any(type(n) is not int or n < 0 or n > 2**53 for n in values) or not sum(values)):
                raise ValueError("Invalid equipment history class counts.")
        model.entity_history = blend
    elif "entity_history" in meta:
        raise ValueError("Equipment history requires classifier package version 2.")
    return model


def read_model(content: bytes) -> tuple[nn.Module, dict[str, Any]]:
    """Load the registered classifier and validate its normalization."""
    model, meta = read_state(content, _classifier, versions=(FORMAT_VERSION, 2))
    if not (model.feature_scale > 0).all():
        raise ValueError("Model normalization scales must be positive.")
    return model, meta


def read_state(content: bytes, factory: Callable[[dict[str, Any]], nn.Module], *,
               versions: tuple[int, ...] = (FORMAT_VERSION,)) -> tuple[nn.Module, dict[str, Any]]:
    """Load numeric state with a caller-supplied, allowlisted architecture factory."""
    if len(content) > MAX_PACKAGE_BYTES:
        raise ValueError("The model package exceeds the supported size.")
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()
            if (len({info.filename for info in members}) != len(members)
                    or any(info.compress_type != zipfile.ZIP_STORED for info in members)):
                raise ValueError("Model package has duplicate or compressed entries.")
            if any(info.flag_bits & 1 for info in members):
                raise ValueError("Encrypted model packages are unsupported.")
            meta = json.loads(archive.read("contract.json"))
            if not isinstance(meta, dict) or meta.get("format_version") not in versions:
                raise ValueError("Unsupported model package version.")
            model = factory(meta)
            expected = model.state_dict()
            if set(archive.namelist()) != {"contract.json", *(f"state/{key}" for key in expected)}:
                raise ValueError("Model state keys disagree with the architecture.")
            for key, tensor in expected.items():
                entry = archive.getinfo(f"state/{key}")
                if entry.file_size != tensor.numel() * tensor.element_size():
                    raise ValueError(f"Wrong tensor size for {key}.")
                dtype = tensor.numpy().dtype
                values = np.frombuffer(archive.read(entry), dtype=dtype.newbyteorder("<"))
                if not np.isfinite(values).all():
                    raise ValueError(f"Model parameter {key} is non-finite.")
                expected[key] = torch.from_numpy(values.astype(dtype, copy=True).reshape(tensor.shape))
            model.load_state_dict(expected)
            model.eval()
            return model, meta
    except (zipfile.BadZipFile, KeyError, TypeError, OverflowError, UnicodeError) as exc:
        raise ValueError(f"Invalid model package: {exc}") from exc


def load_package(path: Path) -> bytes:
    """Read a bounded package, retaining its exact bytes for provenance."""
    with path.open("rb") as source:
        content = source.read(MAX_PACKAGE_BYTES + 1)
    if len(content) > MAX_PACKAGE_BYTES:
        raise ValueError("The model package exceeds the supported size.")
    return content
