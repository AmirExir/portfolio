"""Measure paired CPU inference and AC solution times on identical public-feeder schedules."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
from time import perf_counter_ns
from typing import Any

import numpy as np
import pandapower as pp
import torch

from .ac_benchmark import SOLVER_SETTINGS, solved_targets, violation_mask
from .output_files import new_output
from .predict_radial import predict_feeder, predict_operating_points
from .public_feeder import PublicFeeder, input_graphs, load_public_feeder, sample_dispatch
from .residual_screen import FittedScreen, interval_flags, load_screen, predict_values

MODES = ('voltage', 'thermal')
CASE = 'mv_oberrhein'


def _screen_both(feeder: PublicFeeder, models: dict[str, FittedScreen], scenario: str) -> dict:
    graphs = input_graphs(feeder, scenario)
    result = {}
    for mode in MODES:
        graph = graphs[mode]
        values = predict_values(models[mode], graph.x, graph.edge_index, graph.physics_estimate, graph.feature_names)
        flags = violation_mask(mode, values)
        review = interval_flags(values, models[mode].radius, mode)
        review |= (values <= 0 if mode == 'voltage' else values < 0)
        result[mode] = (values, flags, review)
    return result


def _solve_both(feeder: PublicFeeder) -> tuple[dict, int]:
    start = perf_counter_ns()
    pp.runpp(feeder.net, **SOLVER_SETTINGS)
    solver_ns = perf_counter_ns() - start
    references = solved_targets(feeder.net, feeder.grid)
    return {m: (v, violation_mask(m, v)) for m, v in zip(MODES, references)}, solver_ns


def run(checkpoints: Path, scenarios: int = 100, seed: int = 6381, warmup: int = 5) -> dict[str, Any]:
    """Time both saved models and one paired two-output AC reference, checking path equivalence."""
    if scenarios < 2 or seed < 0 or warmup < 1:
        raise ValueError('Use at least two timed scenarios, a nonnegative seed and at least one warm-up.')
    paths = {m: checkpoints / f'{CASE}-{m}.gmodel' for m in MODES}
    feeder = load_public_feeder(CASE)
    models, digests = {}, {}
    for mode, path in paths.items():
        model, meta = load_screen(path)
        if (meta['case'], meta['mode'], meta['source_case_sha256']) != (CASE, mode, feeder.source_hash):
            raise ValueError('Model case, target or source bytes differ from benchmark configuration.')
        models[mode], digests[mode] = model, meta['artifact_sha256']
    durations = defaultdict(list)
    counts = {mode: {'references': 0, 'ac_violations': 0, 'point_violations': 0, 'review_flags': 0} for mode in MODES}
    # The first yield includes building the case and loading both checkpoints.
    # Include this cost in the end-to-end total and compare every output below.
    batch = predict_operating_points(list(paths.values()), CASE, seed=seed, count=scenarios)
    batch_references = []
    for _ in range(scenarios):
        start = perf_counter_ns()
        frames = next(batch)
        durations['production_batch_two_targets'].append((perf_counter_ns() - start) / 1e6)
        batch_references.append({mode: (f['predicted_vm_pu' if mode == 'voltage' else 'predicted_loading_percent'],
                                        f.point_violation, f.pre_solve_requires_ac_review)
                                 for mode, f in frames.items()})
    for iteration in range(warmup + scenarios):
        # Warm-up uses the last indices, keeping the timed sequence at indices 0..N-1.
        index = (iteration - warmup) % (scenarios + warmup)
        timed = iteration >= warmup
        points = sample_dispatch(feeder, seed, index)
        sample_ns = {}
        order = ('ac', 'model') if index % 2 else ('model', 'ac')
        for method in order:
            start = perf_counter_ns()
            if method == 'model':
                screened = _screen_both(feeder, models, points['id'])
                sample_ns['warm_features_two_models_and_flags'] = perf_counter_ns() - start
            else:
                reference, solver_ns = _solve_both(feeder)
                sample_ns['warm_ac_solve_read_check_and_flag_both'] = perf_counter_ns() - start
                sample_ns['warm_ac_runpp_only'] = solver_ns
        # One-shot calls include the case factory's nominal solve, model reload, sampling and frame assembly.
        start_pair = perf_counter_ns()
        frames = {}
        for mode in MODES if index % 2 == 0 else reversed(MODES):
            start = perf_counter_ns()
            frames[mode] = predict_feeder(paths[mode], CASE, seed=seed, scenario_index=index)
            sample_ns[f'one_shot_predict_feeder_{mode}'] = perf_counter_ns() - start
        sample_ns['one_shot_predict_feeder_two_calls'] = perf_counter_ns() - start_pair
        start = perf_counter_ns()
        initialized = load_public_feeder(CASE)
        sample_ns['source_load_with_topology_and_nominal_solve'] = perf_counter_ns() - start
        sample_dispatch(initialized, seed, index)
        cold_reference, _ = _solve_both(initialized)
        sample_ns['one_shot_ac_source_dispatch_solve_read_check_and_flag_both'] = perf_counter_ns() - start
        for mode in MODES:
            col = 'predicted_vm_pu' if mode == 'voltage' else 'predicted_loading_percent'
            prediction, point, review = screened[mode]
            np.testing.assert_array_equal(prediction, frames[mode][col])
            np.testing.assert_array_equal(point, frames[mode].point_violation)
            np.testing.assert_array_equal(review, frames[mode].pre_solve_requires_ac_review)
            np.testing.assert_allclose(reference[mode][0], cold_reference[mode][0], rtol=0, atol=1e-10)
            np.testing.assert_array_equal(reference[mode][1], cold_reference[mode][1])
            if timed:
                for actual, expected in zip(batch_references[index][mode], (prediction, point, review), strict=True):
                    np.testing.assert_array_equal(actual, expected)
                counts[mode]['references'] += len(prediction)
                counts[mode]['ac_violations'] += int(reference[mode][1].sum())
                counts[mode]['point_violations'] += int(point.sum())
                counts[mode]['review_flags'] += int(review.sum())
        if timed:
            for name, ns in sample_ns.items():
                durations[name].append(ns / 1e6)
    folder = Path(__file__).resolve().parent
    return {
        'schema_version': 1, 'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'case': CASE,
        'source_case_sha256': feeder.source_hash, 'model_sha256': digests,
        'source_sha256': {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in (
            Path(__file__).name, 'public_feeder.py', 'radial_features.py', 'predict_radial.py',
            'ac_benchmark.py', 'residual_screen.py', 'model_artifact.py')},
        'platform': platform.platform(), 'cpu_architecture': platform.machine(), 'python': platform.python_version(),
        'versions': {p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'pandas', 'torch', 'torch-geometric', 'pandapower')},
        'threads': {'torch_intraop': torch.get_num_threads(), 'torch_interop': torch.get_num_interop_threads()},
        'numba_installed': importlib.util.find_spec('numba') is not None, 'solver_settings': SOLVER_SETTINGS,
        'scenarios': scenarios, 'scenario_indices': [0, scenarios - 1], 'warmups_excluded': warmup, 'seed': seed,
        'batch_total_ms_including_case_load': sum(durations['production_batch_two_targets']),
        'batch_first_point_ms': durations['production_batch_two_targets'][0],
        'units': 'milliseconds per complete operating point', 'clock': 'perf_counter_ns',
        'procedures': {
            'warm': 'One resident case with static topology, two resident models. Generate dispatch before timing either path, alternate AC/model order. CPU, batch size 1, both quantities.',
            'one_shot_models': 'Two real predict_feeder calls per dispatch, alternating first mode. Reload model and public case for each call, sample dispatch, compute graphs, predict, flag and construct full DataFrame. No verify_ac.',
            'production_batch': 'One predict_operating_points call for both checkpoints, all timed dispatches. Includes source/model load on first point, schedule generation, both result frames and decisions, excludes CSV serialization.',
            'one_shot_ac': 'Load the public source (including nominal solve and static topology), set identical dispatch, run one AC solve, verify terminal-current results and classify both quantities.',
            'AC': 'Both quantities from one Newton-Raphson solve with DC angle initialization, charging/taps and source switches. Recomputes state at each draw; no numba or previous-state initialization.',
            'excluded': 'All paths exclude Python startup and module import, disk output and UI rendering. Warm paths exclude case and model loading and schedule generation. One-shot timings use warm interpreter and OS file cache.'},
        'validation': {'checks': 'Every warm and one-shot estimate and flag agreed exactly; both AC paths agreed within 1e-10 target units; every solve converged.', 'counts': counts},
        'timings_ms': {name: {'samples': len(values), 'median': float(np.median(values)),
                              'p95': float(np.percentile(values, 95))} for name, values in durations.items()},
    }


def main() -> None:
    """Record a new timing report without replacing prior benchmark output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scenarios', type=int, default=100)
    parser.add_argument('--seed', type=int, default=6381)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with new_output(args.output) as target:
        report = run(args.checkpoints, args.scenarios, args.seed)
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['timings_ms'], indent=2))


if __name__ == '__main__':
    main()
