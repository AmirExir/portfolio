"""Locate reusable screening models in a local study or the public demo."""
from __future__ import annotations

import os
from pathlib import Path


def screen_directory(kind: str) -> Path:
    """Respect explicit study paths and use packaged examples on a fresh checkout."""
    if kind not in {"ieee", "feeder"}:
        raise ValueError(f"Unknown screening workflow: {kind}")
    if kind == "feeder" and os.environ.get("GNN_SCREEN_DIR"):
        return Path(os.environ["GNN_SCREEN_DIR"])
    if kind == "ieee" and os.environ.get("GNN_STUDY_DIR"):
        return Path(os.environ["GNN_STUDY_DIR"]) / kind
    project = Path(__file__).resolve().parent
    local = project / "runs" / "reference" / kind
    return local if local.is_dir() else project / "demo" / kind
