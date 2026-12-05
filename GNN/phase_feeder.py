"""Unbalanced phase-voltage screening on the pinned public IEEE 13-node OpenDSS feeder."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator
from urllib.request import urlopen

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch_geometric.data import Data

from .ac_benchmark import violation_mask
from .output_files import new_output
from .residual_screen import fit_screen, predict_values, score_screen

REVISION = '2f65ebd3ea21546102fc96345fc0cee7bcf33537'
SOURCE = f'https://raw.githubusercontent.com/dss-extensions/electricdss-tst/{REVISION}/Version8/Distrib/IEEETestCases/13Bus/'
HASHES = {'IEEE13Nodeckt.dss': 'f7b882095f3c225e8b450e290e33c320d23ec5495f8de40bc83a2b3b83d4bd13',
          'IEEELineCodes.dss': '4bc8e3a0b24ad7b1cb4321f1c3b6c8458b646dd3a83b3cd11cccc02444624cb2',
          'IEEE13Node_BusXY.csv': 'f8dd1528c72f339ebf41bf1355ed64ef12fbe30864fcc839ed5e5e9dc527846e'}
FEATURES = ['phase_A', 'phase_B', 'phase_C', 'base_ln_kv', 'nominal_reference_vm_pu', 'fixed_capacitor_kvar_share',
            'local_wye_kw_share', 'local_wye_kvar_share', 'local_delta_kw_share', 'local_delta_kvar_share',
            'feeder_phase_kw_share', 'feeder_phase_kvar_share']


def _checked(name: str, data: bytes) -> bytes:
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f'Public source hash mismatch for {name}')
    return data


def verify_sources(root: Path) -> None:
    """Require the three original upstream files before compiling an executable DSS case."""
    for name in HASHES:
        _checked(name, (root / name).read_bytes())


def fetch_sources(root: Path) -> None:
    """Fetch the pinned public files on explicit request, publishing only after verifying hashes."""
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        verify_sources(root)
        return
    files = {}
    for name in HASHES:
        upstream = 'IEEELineCodes.DSS' if name == 'IEEELineCodes.dss' else name
        with urlopen(SOURCE + upstream, timeout=30) as response:
            files[name] = _checked(name, response.read(64 * 1024))
    for name, data in files.items():
        with new_output(root / name) as temp:
            temp.write_bytes(data)


@contextmanager
def _case(root: Path) -> Iterator[tuple[Any, str]]:
    from dss import DSS

    with TemporaryDirectory() as directory:
        dest = Path(directory)
        for name in HASHES:
            (dest / name).write_bytes(_checked(name, (root / name).read_bytes()))
        engine = DSS.NewContext()
        engine.AllowChangeDir = engine.AllowDOScmd = engine.AllowEditor = engine.AllowForms = False
        yield engine, f'compile "{dest / "IEEE13Nodeckt.dss"}"'


def _targets(circuit: Any, names: list[str]) -> np.ndarray:
    sol = circuit.Solution
    if not sol.Converged or not sol.ControlActionsDone:
        raise ValueError('OpenDSS snapshot failed to converge or regulator actions did not settle.')
    if circuit.AllNodeNames != names:
        raise ValueError('The source phase-node identities or ordering changed.')
    values = np.array(circuit.AllBusVmagPu, dtype=float)
    if len(values) != len(names) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Unserved or invalid bus-phase voltage reference.')
    return values


def _terminals(circuit: Any, index: dict[str, int]) -> list[int]:
    element = circuit.ActiveCktElement
    bus = element.BusNames[0].split('.')[0].lower()
    return [index[f'{bus}.{n}'] for n in element.NodeOrder[:element.NumConductors] if n != 0]


def _nominal(c: Any) -> dict:
    names = c.AllNodeNames
    index = {n: i for i, n in enumerate(names)}
    phases = np.array([int(s.rsplit('.', 1)[1]) for s in names])
    if len(index) != len(names) or not np.isin(phases, [1, 2, 3]).all():
        raise ValueError('Expected unique phase A/B/C nodes of the supported feeder.')
    base_kv = []
    for name in names:
        c.SetActiveBus(name.rsplit('.', 1)[0]); base_kv.append(c.ActiveBus.kVBase)
    baseline = _targets(c, names)
    physical = np.asarray(c.AllBusVolts).view(np.complex128)
    if not np.allclose(np.abs(physical) / (1000 * np.asarray(base_kv)), baseline, rtol=1e-8, atol=1e-10):
        raise ValueError('Power-flow magnitudes do not match declared line-neutral kV bases.')
    # The static nominal admittance pattern preserves phase coupling, including delta/wye windings.
    order = [n.lower() for n in c.YNodeOrder]
    if set(order) != set(names) or len(order) != len(names):
        raise ValueError('OpenDSS admittance ordering and monitored phase nodes differ.')
    y = np.asarray(c.SystemY).view(np.complex128).reshape(len(names), -1)
    loc = [order.index(n) for n in names]
    mask = np.abs(y[np.ix_(loc, loc)]) > 1e-12
    np.fill_diagonal(mask, False)
    edges = torch.tensor(np.array(np.nonzero(mask | mask.T)), dtype=torch.long)
    caps = np.zeros(len(names))
    for cap in c.Capacitors.AllNames:
        c.Capacitors.Name = cap
        ids = _terminals(c, index)
        caps[ids] += c.Capacitors.kvar / len(ids)
    bases, connections, models = [], [], []
    load_names = c.Loads.AllNames
    for load in load_names:
        c.Loads.Name = load
        bases.append([c.Loads.kW, c.Loads.kvar]); models.append(int(c.Loads.Model))
        connections.append((_terminals(c, index), bool(c.Loads.IsDelta)))
    lines = Counter()
    switches = 0
    for line in c.Lines.AllNames:
        c.Lines.Name = line
        switches += int(c.Lines.IsSwitch)
        lines[str(c.ActiveCktElement.NumPhases)] += 1
    inventory = {'compiled_bus_names': c.NumBuses, 'phase_nodes': len(names), 'phase_counts': dict(Counter(map(str, phases))),
                 'lines_by_phase_count_including_switch': dict(lines), 'line_switches': switches,
                 'transformer_records_including_regulators': c.Transformers.Count, 'regulators': c.RegControls.Count,
                 'capacitor_banks': c.Capacitors.Count, 'loads': len(load_names),
                 'delta_loads': sum(delta for _, delta in connections), 'wye_loads': sum(not delta for _, delta in connections),
                 'load_models': dict(Counter(map(str, models))), 'directed_admittance_edges': edges.size(1)}
    return {'names': names, 'phases': phases, 'edges': edges, 'nominal': baseline, 'load_names': load_names,
            'base_pq': np.array(bases), 'connections': connections, 'inventory': inventory,
            'static': np.column_stack((np.eye(3)[phases-1], base_kv, baseline, caps))}


def _operating_point(c: Any, base: dict, factors: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    pq = base['base_pq'] * factors[:, None]
    local = np.zeros((len(base['names']), 4))
    for name, (nodes, delta), (p, q) in zip(base['load_names'], base['connections'], pq):
        c.Loads.Name = name
        c.Loads.kW = p
        c.Loads.kvar = q
        start = 2 if delta else 0
        local[nodes, start:start+2] += np.array([p, q]) / len(nodes)
    totals = local[:, :2] + local[:, 2:]
    aggregate = np.stack([totals[base['phases'] == ph].sum(axis=0) for ph in (1, 2, 3)])
    features = np.column_stack((base['static'], local, aggregate[base['phases']-1]))
    c.Solution.Solve()
    targets = _targets(c, base['names'])
    taps = []
    for name in c.RegControls.AllNames:
        c.RegControls.Name = name
        taps.append(int(c.RegControls.TapNumber))
    return features, targets, taps


def sensitivity(root: Path) -> list[dict]:
    """Compare uniform ±20% load cases from the same source with all regulator controls active."""
    rows = []
    with _case(root) as (engine, compile_command):
        engine.Text.Command = compile_command
        base = _nominal(engine.ActiveCircuit)
        for factor in (0.8, 1.0, 1.2):
            engine.Text.Command = compile_command
            _, vm, taps = _operating_point(engine.ActiveCircuit, base, np.full(len(base['load_names']), factor))
            by_phase = {str(p): {'min_pu': float(vm[base['phases']==p].min()), 'max_pu': float(vm[base['phases']==p].max())}
                        for p in (1, 2, 3)}
            rows.append({'load_scale': factor, 'voltage_by_phase': by_phase, 'regulator_tap_steps': taps,
                         'regulator_names': engine.ActiveCircuit.RegControls.AllNames, 'converged': True})
    return rows


def make_phase_study(root: Path, scenarios: int, seed: int) -> tuple[list[Data], dict]:
    """Generate independent fixed-topology snapshots with per-load PQ schedules and phase-level labels."""
    if min(seed, scenarios - 1) < 0:
        raise ValueError('Need positive scenario count and nonnegative seed.')
    graphs = []
    with _case(root) as (engine, compile_command):
        engine.Text.Command = compile_command
        base = _nominal(engine.ActiveCircuit)
        taps = []
        for i in range(scenarios):
            engine.Text.Command = compile_command  # Restores nominal regulator taps and clears prior control history.
            rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
            factors = rng.uniform(0.55, 1.35) * rng.uniform(0.75, 1.25, len(base['load_names']))
            try:
                x, voltage, tap = _operating_point(engine.ActiveCircuit, base, factors)
            except (ValueError, RuntimeError) as exc:
                raise RuntimeError(f'IEEE13 scenario seed {seed}, index {i} failed: {exc}') from exc
            taps.append(tap)
            label = f'ieee13-{seed}-{i}'
            graphs.append(Data(x=torch.tensor(x, dtype=torch.float32), edge_index=base['edges'], entity_ids=base['names'],
                               scenario_id=label, split_group_id=label, feature_names=FEATURES,
                               physical_target=torch.from_numpy(voltage), physics_estimate=torch.from_numpy(base['nominal']),
                               physics_baseline_prediction=torch.tensor(violation_mask('voltage', base['nominal'])).long(),
                               y=torch.tensor(violation_mask('voltage', voltage)).long(), class_count=2,
                               scheduled_kw_kvar=(base['base_pq'] * factors[:,None]).reshape(-1)))
        metadata = {'source_revision': REVISION, 'source_base_url': SOURCE, 'source_sha256': HASHES,
                    'engine': engine.Version, 'numpy': np.__version__, 'torch': str(torch.__version__),
                    'solver_mode': 'native source snapshot, static controls, freshly compiled per scenario',
                    'max_control_iterations': engine.ActiveCircuit.Solution.MaxControlIterations,
                    'sampling': 'PCG64 SeedSequence([seed,i]); device base PQ times one uniform(0.55,1.35) per case times independent uniform(0.75,1.25) per load',
                    'inventory': base['inventory'], 'seed': seed, 'converged_scenarios': len(graphs),
                    'regulator_tap_step_ranges': dict(zip(engine.ActiveCircuit.RegControls.AllNames,
                        [[int(lo), int(hi)] for lo,hi in zip(np.min(taps,axis=0),np.max(taps,axis=0))])),
                    'scheduled_load_order': base['load_names'], 'feature_names': FEATURES, 'phase_node_ids': base['names'],
                    'voltage_units': 'line-neutral pu on the OpenDSS bus kV base',
                    'criteria': 'experiment only; violation outside the inclusive band [0.95,1.05] pu'}
    return graphs, metadata


def _metrics(truth: np.ndarray, prediction: np.ndarray) -> dict:
    violation = violation_mask('voltage', truth)
    flagged = violation_mask('voltage', prediction)
    tp = int((flagged & violation).sum())
    error = prediction - truth
    return {'observations': int(truth.size), 'low': int((truth < .95).sum()), 'high': int((truth > 1.05).sum()),
            'mae_pu': float(np.abs(error).mean()), 'rmse_pu': float(np.sqrt(np.mean(error**2))),
            'max_absolute_error_pu': float(np.abs(error).max()), 'true_positives': tp,
            'false_negatives': int((~flagged & violation).sum()), 'false_positives': int((flagged & ~violation).sum()),
            'recall': tp / int(violation.sum()) if violation.any() else None,
            'precision': tp / int(flagged.sum()) if flagged.any() else None}


def evaluate(graphs: list[Data], epochs: int, seed: int) -> dict:
    """Fit the phase graph correction and a complete-schedule ridge baseline on identical train groups."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    screen, held = fit_screen(graphs, epochs, seed)
    ids = set(screen.report['splits']['train'])
    train = [g for g in graphs if g.scenario_id in ids]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(np.stack([g.scheduled_kw_kvar for g in train]), np.stack([g.physical_target.numpy() for g in train]))
    truth = np.stack([g.physical_target.numpy() for g in held])
    candidates = {
        'nominal_snapshot': np.stack([g.physics_estimate.numpy() for g in held]),
        'ridge': ridge.predict(np.stack([g.scheduled_kw_kvar for g in held])),
        'phase_gnn': np.stack([predict_values(screen, g.x, g.edge_index, g.physics_estimate, g.feature_names) for g in held]),
    }
    phase = np.array([int(n.rsplit('.',1)[1]) for n in held[0].entity_ids])
    report = {}
    for name, values in candidates.items():
        report[name] = {'all': _metrics(truth, values), 'by_phase': {str(i): _metrics(truth[:,phase==i], values[:,phase==i])
                                                                    for i in (1,2,3)}}
    with_band = score_screen(screen, held, 'voltage')['screen_with_review_band']
    return {'test': report, 'training': screen.report, 'review_band': with_band,
            'ridge_configuration': 'StandardScaler, Ridge(alpha=1), independent voltage output per source phase node; 15 complete scheduled load P/Q pairs, training groups only',
            'gnn_architecture': 'GraphSAGE residual to nominal snapshot; zero-correction and local vs global-context checkpoint selected on validation, separate calibration groups'}


def main() -> None:
    """Run and record the independent unbalanced power-flow and phase-voltage experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--fetch', action='store_true', help='Download and verify pinned public case files')
    parser.add_argument('--output', type=Path, required=True, help='New JSON report')
    parser.add_argument('--scenarios', type=int, default=240)
    parser.add_argument('--seed', type=int, default=6817)
    parser.add_argument('--fit-seed', type=int, default=391)
    parser.add_argument('--epochs', type=int, default=60, help='Maximum epochs per validation-selected training stage')
    args = parser.parse_args()
    if args.scenarios < 10 or min(args.seed, args.fit_seed) < 0 or args.epochs < 1:
        parser.error('Use at least ten independent scenarios, positive epochs and nonnegative seeds.')
    torch.set_num_threads(1)
    if args.fetch:
        fetch_sources(args.source_dir)
    with new_output(args.output) as temp:
        graphs, meta = make_phase_study(args.source_dir, args.scenarios, args.seed)
        results = evaluate(graphs, args.epochs, args.fit_seed)
        folder = Path(__file__).resolve().parent
        report = {'schema_version': 1, 'executed_at': datetime.now(timezone.utc).isoformat(), 'study': meta,
                  'code_sha256': {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in
                                  ('phase_feeder.py', 'residual_screen.py', 'gnn_clean.py', 'ac_benchmark.py')},
                  'versions': {p: version(p) for p in ('scikit-learn', 'dss-python', 'dss-python-backend', 'torch-geometric')},
                  'sensitivity': sensitivity(args.source_dir), **results}
        temp.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    print(json.dumps({k:v['all'] for k,v in results['test'].items()}, indent=2))


if __name__ == '__main__':
    main()
