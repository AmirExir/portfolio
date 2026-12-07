"""Rebuild continuous AC thermal targets for the original accepted classifier groups."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandapower
import torch

from .activs_residual_data import FEATURE_NAMES, TERMINAL_COLUMNS, scheduled_inputs, terminal_targets
from .activs_source import SOURCE_SHA256
from .activs_thermal_features import THERMAL_TARGET, ThermalStudyCase, code_hashes
from .activs_thermal_probe import solve
from .ieee_benchmark import SOLVER
from .model_artifact import load_package, read_state
from .output_files import new_output
from .predict_activs_thermal import restore_thermal

DEMO = Path(__file__).resolve().parent / "demo" / "ieee"
_worker_study: ThermalStudyCase


def digest(path: Path) -> str:
    """Return the SHA-256 of exact file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path: Path, **arrays: np.ndarray) -> str:
    with new_output(path) as temporary:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    return digest(path)


def _initialize(case: Path) -> None:
    global _worker_study
    torch.set_num_threads(1)
    _worker_study = ThermalStudyCase(case)


def _generate(args: tuple[dict, int, Path]) -> tuple[str, str]:
    archived, seed, directory = args
    index = archived["index"]
    x, prior, net, p, record = scheduled_inputs(_worker_study, seed, index)
    if not np.isclose(record["demand_mw"], archived["demand_mw"], atol=1e-6, rtol=0):
        raise ValueError(f"Group {index} failed the archive's pre-solve demand check.")
    solve(net, _worker_study.units, p, record)
    target = terminal_targets(_worker_study, net, record)
    if (record["positive_branch_indices"] != archived["positive_branch_indices"]
            or not np.isclose(record["max_loading_percent"], archived["max_loading_percent"], rtol=0, atol=1e-6)):
        raise ValueError(f"Group {index} failed to reproduce the archived AC result.")
    group_id = f"intact-{index:06d}"
    return group_id, _save(directory / f"{group_id}.npz", x=x, prior=prior, target=target)


def _read_confirmation(path: Path, contract: dict) -> tuple[list[dict], str, dict[str, Any]]:
    content = path.read_bytes()
    if path.suffix == ".gz":
        content = gzip.decompress(content)
    report = json.loads(content)
    all_records = report["records"]
    if (report["seed"] != contract["seed"] or report["source"]["case_sha256"] != SOURCE_SHA256
            or report["groups"] != len(all_records)
            or sorted(r["index"] for r in all_records) != list(range(len(all_records)))):
        raise ValueError("Confirmation case, seed, draw count or scenario indices are inconsistent.")
    accepted = [r for r in all_records if r["status"] == "accepted"]
    expected = contract["split_ids"]
    members = [s for split in ("train", "validation", "test") for s in expected[split]]
    if len(set(members)) != len(members) or set(members) != {f"intact-{r['index']:06d}" for r in accepted}:
        raise ValueError("Classifier partitions disagree with the archived accepted groups.")
    return accepted, hashlib.sha256(content).hexdigest(), report["summary"]


def replay(case: Path, classifier: Path, confirmation: Path, output: Path, workers: int) -> dict:
    """Create a new dataset. Only a fully written manifest certifies successful completion."""
    if workers < 1:
        raise ValueError("Specify at least one worker.")
    _, contract = read_state(load_package(classifier), restore_thermal)
    accepted, archive_hash, summary = _read_confirmation(confirmation, contract)
    study = ThermalStudyCase(case)
    rows = study.branches()
    output.mkdir(parents=True, exist_ok=False)
    network_hash = _save(output / "network.npz", edge_index=study.edges.numpy(),
                         rating_mva=rows.source_rate_a_mva.to_numpy(dtype=float),
                         branch_row=rows.matpower_branch_row_1based.to_numpy(dtype=int),
                         from_bus=rows.source_from_bus.to_numpy(dtype=int), to_bus=rows.source_to_bus.to_numpy(dtype=int))
    args = [(r, contract["seed"], output) for r in accepted]
    files = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize, initargs=(case,)) as pool:
        for index, (name, checksum) in enumerate(pool.map(_generate, args), 1):
            files[name] = checksum
            if index % 20 == 0 or index == len(args):
                print(f"Checked and saved {index}/{len(args)} original AC groups", flush=True)
    hashes = code_hashes()
    for module in ("activs_residual_data.py", "activs_residual_replay.py"):
        hashes[module] = digest(Path(__file__).with_name(module))
    manifest = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
                    case_sha256=SOURCE_SHA256, classifier_sha256=digest(classifier),
                    confirmation_sha256=archive_hash, seed=contract["seed"], split_ids=contract["split_ids"],
                    group_generator_summary=summary, target=THERMAL_TARGET,
                    terminal_columns=TERMINAL_COLUMNS, feature_names=FEATURE_NAMES, solver=SOLVER,
                    versions=dict(numpy=np.__version__, pandapower=pandapower.__version__, torch=str(torch.__version__)),
                    code_sha256=hashes, network_sha256=network_hash, scenario_sha256=files)
    with new_output(output / "manifest.json") as temp:
        temp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def main() -> None:
    """Run the paired AC replay into a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-file", type=Path, default=DEMO / "case_ACTIVSg2000.m")
    parser.add_argument("--classifier", type=Path, default=DEMO / "thermal" / "activsg2000-thermal.gmodel")
    parser.add_argument("--confirmation", type=Path, default=DEMO / "thermal" / "activsg2000-confirmation.json.gz")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    replay(args.case_file, args.classifier, args.confirmation, args.output, args.workers)


if __name__ == "__main__":
    main()
