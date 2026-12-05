"""Run public radial AC power flows, fit screens and evaluate cross-case transfer."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import torch
import torch_geometric

from .ac_benchmark import CASES, generate_study
from .gnn_clean import train_gnn_multi_graph
from .output_files import new_output
from .residual_screen import fit_screen, save_screen, score_screen


def _write(path: Path, report: dict) -> None:
    body = json.dumps(report, indent=2, allow_nan=False)
    with new_output(path) as temp:
        temp.write_text(body + "\n", encoding="utf-8")


def run(cases: list[str], output: Path, scenarios: int = 160, epochs: int = 40,
        study_seed: int = 71, fit_seed: int = 42) -> None:
    """Fit each named case separately and evaluate the frozen screens on each test split."""
    if not cases or set(cases) - CASES.keys() or len(set(cases)) != len(cases):
        raise ValueError(f"Select distinct public cases from {sorted(CASES)}")
    if scenarios < 10 or epochs < 1 or min(study_seed, fit_seed) < 0:
        raise ValueError("Use at least 10 scenarios, positive epochs and nonnegative seeds")
    output.mkdir(parents=True, exist_ok=False)
    folder = Path(__file__).resolve().parent
    details = {"started_at": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
               "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
               "machine": platform.machine(), "torch_threads": torch.get_num_threads(),
               "cases": cases, "scenarios_per_case": scenarios, "epochs": epochs, "fit_seed": fit_seed,
               "study_seeds": {c: study_seed + i for i, c in enumerate(cases)},
               "code_sha256": {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in
                               ("run_ac_study.py", "gnn_clean.py", "residual_screen.py", "ac_benchmark.py",
                                "public_feeder.py", "radial_features.py")}}
    _write(output / "run.json", details)
    screens, holdouts = {}, {}
    for case in cases:
        print(f"Solving {scenarios} scenarios on {case}", flush=True)
        start = perf_counter()
        study = generate_study(case, scenarios, details["study_seeds"][case])
        _write(output / f"{case}-study.json", {**study.metadata, "generation_seconds": perf_counter() - start})
        for mode, graphs in study.graphs.items():
            print(f"Training {mode} on {case}", flush=True)
            _, history = train_gnn_multi_graph(graphs, epochs=epochs, seed=fit_seed, model_type="auto", batch_size=16)
            classification = dict(history.attrs["evaluation"])
            classification.pop("study_manifest")
            start = perf_counter()
            screen, held_out = fit_screen(graphs, epochs, fit_seed)
            if set(classification["splits"]["test"]) != {g.scenario_id for g in held_out}:
                raise ValueError("Classifier and continuous screen used different test scenarios")
            _write(output / f"{case}-{mode}-fit.json", {"classifier": classification, "residual": screen.report,
                   "residual_fit_seconds": perf_counter() - start})
            save_screen(output / f"{case}-{mode}.gmodel", screen, case, mode, study.metadata["source_case_sha256"])
            screens[case, mode], holdouts[case, mode] = screen, held_out
    scores = {}
    for (source, mode), screen in screens.items():
        for target in cases:
            result = score_screen(screen, holdouts[target, mode], mode)
            result["calibration_applicability"] = (
                "same_case_scenario_population" if source == target else "unverified_cross_case_transfer"
            )
            scores.setdefault(source, {}).setdefault(target, {})[mode] = result
            print(f"{source} -> {target} {mode}: MAE {result['radial']['mae']:.5g} -> "
                  f"{result['corrected']['mae']:.5g}, missed {result['corrected']['false_negatives']} / "
                  f"{result['corrected']['positives']}", flush=True)
    _write(output / "scores.json", scores)


def main() -> None:
    """Command-line entry point for reproducible CPU or CUDA-classifier comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=["mv_oberrhein"])
    parser.add_argument("--scenarios", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--study-seed", type=int, default=71)
    parser.add_argument("--fit-seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    run(args.cases, args.output, args.scenarios, args.epochs, args.study_seed, args.fit_seed)


if __name__ == "__main__":
    main()
