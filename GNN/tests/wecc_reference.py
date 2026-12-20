"""Independent AC and classical swing-equation reference for the pinned WECC 179 pair.

Only RAW tokenization is shared with the adapter. The source hashes restrict the
model to one online machine per regulated bus, zero stator resistance, in-service
circuits, fixed real transformer taps and a 100 MVA, 60 Hz system base.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from GNN.raw_interchange import _source_records
from GNN.tests.wecc_scale import REPLICA_PV_MW, wecc_pair

_BASE_MVA = 100.0


def _network(tables: dict[str, list[list[str]]], index: dict[int, int],
             series_offset: complex = 0j) -> tuple[np.ndarray, np.ndarray]:
    """Stamp the passive admittance matrix and aggregate constant-power demand in pu."""
    y = np.zeros((len(index), len(index)), complex)
    demand = np.zeros(len(index), complex)

    def stamp(row: list[str], z: complex, charging: float = 0.0, tap: float = 1.0) -> None:
        i, j = index[int(row[0])], index[int(row[1])]
        z += series_offset
        y[i, i] += (1 / z + 0.5j * charging) / tap**2
        y[j, j] += 1 / z + 0.5j * charging
        y[i, j] -= 1 / (z * tap)
        y[j, i] -= 1 / (z * tap)

    for row in tables["branch"]:
        stamp(row, complex(float(row[3]), float(row[4])), float(row[5]))
    xf = tables["transformer"]
    for k in range(0, len(xf), 4):
        impedance, first = xf[k + 1], xf[k + 2]
        stamp(xf[k], complex(float(impedance[0]), float(impedance[1])), tap=float(first[0]))
    for row in tables["fixed shunt"]:
        i = index[int(row[0])]
        y[i, i] += complex(float(row[3]), float(row[4])) / _BASE_MVA
    for row in tables["load"]:
        demand[index[int(row[0])]] += complex(float(row[5]), float(row[6])) / _BASE_MVA
    return y, demand


def _power_flow(buses: list[list[str]], gens: list[list[str]], terminals: np.ndarray,
                y: np.ndarray, demand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve P at non-swing buses and Q at PQ buses using the RAW starting phasors."""
    kind = np.array([int(b[3]) for b in buses])
    non_swing, pq = kind != 3, kind == 1
    angle = np.deg2rad([float(b[8]) for b in buses])
    vm = np.array([float(b[7]) for b in buses])
    vm[terminals] = [float(g[6]) for g in gens]
    dispatch = np.zeros(len(buses))
    dispatch[terminals] = [float(g[2]) / _BASE_MVA for g in gens]

    def phasor(x: np.ndarray) -> np.ndarray:
        a, v = angle.copy(), vm.copy()
        a[non_swing], v[pq] = np.split(x, [non_swing.sum()])
        return v * np.exp(1j * a)

    def mismatch(x: np.ndarray) -> np.ndarray:
        v = phasor(x)
        s = v * (y @ v).conj() + demand - dispatch
        return np.r_[s.real[non_swing], s.imag[pq]]

    solution = root(mismatch, np.r_[angle[non_swing], vm[pq]], method="hybr", tol=1e-11)
    residual = np.max(np.abs(solution.fun))
    if not solution.success or not residual < 1e-8:
        raise RuntimeError(f"Reference AC mismatch {residual:g} pu. {solution.message}")
    v = phasor(solution.x)
    power = (v * (y @ v).conj() + demand)[terminals]
    q = power.imag * _BASE_MVA
    for g, value in zip(gens, q, strict=True):
        if not float(g[5]) < value < float(g[4]):
            raise ValueError(f"Reference AC generator at bus {g[0]} reached a Q limit ({value:g} Mvar).")
    return v, power


def solve_reference(raw: bytes, dyr: bytes, times: np.ndarray, *, start_s: float, clear_s: float,
                    xf_pu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve a bus 2 fault with R=0, returning V (complex pu), delta (rad), omega (pu).

    Rows follow the requested times in seconds, columns the RAW bus or generator
    order. Voltages at switching times are the left limits. Loads become fixed
    admittances at the AC solution. The post-clear network is intact.
    """
    wecc_pair(raw, dyr, 1)  # fail closed on any change to the reference inputs
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all() or times[0] < 0
            or np.any(np.diff(times) <= 0) or not 0 < start_s < clear_s < times[-1]
            or not np.isfinite(xf_pu) or xf_pu <= 0):
        raise ValueError("Provide ordered finite samples through fault clearance and positive X.")

    _, tables = _source_records(raw)
    index = {int(row[0]): i for i, row in enumerate(tables["bus"])}
    gens = tables["generator"]
    terminals = np.array([index[int(row[0])] for row in gens])
    # A separate PF with the series perturbation in ANDES 2.0.0 Line.yhk
    # determines the dispatch needed to reproduce the swing in each PV copy.
    adjusted, demand = _network(tables, index, series_offset=1e-8 + 1e-8j)
    _, dispatch = _power_flow(tables["bus"], gens, terminals, adjusted, demand)
    swing_mw = dispatch[terminals == index[76]].real.item() * _BASE_MVA
    if not abs(swing_mw - REPLICA_PV_MW) < 1e-6:
        raise RuntimeError(f"Synthetic PV dispatch does not reproduce the solved swing ({swing_mw} MW).")

    # All pass/fail comparisons use the unmodified RAW impedances.
    y, demand = _network(tables, index)
    v0, power = _power_flow(tables["bus"], gens, terminals, y, demand)

    hd = {(int(bus), ident): (float(h), float(d))
          for bus, _, ident, h, d in (line.split() for line in dyr.decode("ascii").split("/") if line.strip())}
    inertia, damping = np.array([hd[int(r[0]), r[1]] for r in gens]).T
    scale = np.array([float(g[8]) for g in gens]) / _BASE_MVA
    z = 1j * np.array([float(g[10]) for g in gens]) / scale
    emf = v0[terminals] + z * (power / v0[terminals]).conj()

    # Eliminate algebraic voltages once per topology using Norton equivalents.
    y[np.diag_indices(len(index))] += demand.conj() / abs(v0)**2
    y[terminals, terminals] += 1 / z
    sources = np.zeros((len(index), len(terminals)), complex)
    sources[terminals, np.arange(len(terminals))] = 1 / z
    intact = np.linalg.solve(y, sources)
    if not np.max(abs(intact @ emf - v0)) < 1e-8:
        raise RuntimeError("Reference Norton reduction failed to reproduce the AC equilibrium.")
    y[index[2], index[2]] += 1 / (1j * xf_pu)
    faulted = np.linalg.solve(y, sources)

    state = np.r_[np.angle(emf), np.ones(len(terminals))]
    states = np.tile(state, (len(times), 1))
    voltage = np.tile(v0, (len(times), 1))
    for begin, end, transfer in ((start_s, clear_s, faulted), (clear_s, times[-1], intact)):
        terminal_map = transfer[terminals]

        def swing(t: float, x: np.ndarray) -> np.ndarray:
            delta, omega = np.split(x, 2)
            e = abs(emf) * np.exp(1j * delta)
            current = (e - terminal_map @ e) / z
            pe = (e * current.conj()).real
            accel = ((power.real - pe) / scale - damping * (omega - 1)) / (2 * inertia)
            return np.r_[2 * np.pi * 60 * (omega - 1), accel]

        result = solve_ivp(swing, (begin, end), state, method="DOP853", dense_output=True,
                           rtol=1e-11, atol=1e-13)
        if not result.success:
            raise RuntimeError(f"Reference integration failed. {result.message}")
        state = result.y[:, -1]
        select = (times > begin) & (times <= end)
        if select.any():
            states[select] = result.sol(times[select]).T
            internal = abs(emf) * np.exp(1j * states[select, :len(terminals)])
            voltage[select] = internal @ transfer.T
    return voltage, states[:, :len(terminals)], states[:, len(terminals):]
