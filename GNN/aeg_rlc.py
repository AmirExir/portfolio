"""Instantaneous linear circuit simulation with a bounded native SPICE netlist subset."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil, isclose, isfinite
from pathlib import Path
import re

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

MAX_BYTES = 128 * 1024
MAX_ELEMENTS = 128
MAX_NODES = 64
MAX_STEPS = 10_000
DEMO = Path(__file__).with_name("demo") / "emt" / "series_energization.cir"
_SUFFIXES = {"": 1.0, "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3,
             "k": 1e3, "meg": 1e6, "g": 1e9, "t": 1e12}
_NUMBER = re.compile(r"([+-]?(?:(?:\d+\.?\d*)|(?:\.\d+))(?:e[+-]?\d+)?)(meg|[fpnumkgt]?)", re.I)
_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")


@dataclass(frozen=True)
class Element:
    """Two-terminal element with passive sign convention from its first node to its second."""
    name: str
    kind: str
    positive: str
    negative: str
    waveform: str
    values: tuple[float, ...]

    def evaluate(self, times: np.ndarray) -> np.ndarray:
        """Evaluate the specified source at the actual sample times, including t=0."""
        if self.waveform == "pwl":
            return np.interp(times, self.values[::2], self.values[1::2])
        if self.waveform == "sin":
            offset, peak, hz, delay, damping, degrees = self.values
            elapsed = np.maximum(times - delay, 0.)
            return offset + peak * np.exp(-damping * elapsed) * np.sin(2*np.pi*hz*elapsed + np.deg2rad(degrees))
        return np.full_like(times, self.values[0])


@dataclass(frozen=True)
class Circuit:
    """Validated input with original source hash, part IDs, reporting grid and declared duration."""
    title: str
    digest: str
    nodes: tuple[str, ...]
    elements: tuple[Element, ...]
    timestep_s: float
    duration_s: float


def _steps(span: float, step: float) -> int:
    """Count uniform intervals without an extra interval from SI-suffix rounding."""
    ratio = span / step
    if not isfinite(ratio):
        raise ValueError("Requested timestep is too small for the study duration.")
    nearest = round(ratio)
    return max(1, nearest if isclose(ratio, nearest, rel_tol=1e-14) else ceil(ratio))


def _number(text: str) -> float:
    m = _NUMBER.fullmatch(text)
    if not m:
        raise ValueError(f"Expected a literal SPICE number or scale suffix, got {text!r}.")
    value = float(m[1]) * _SUFFIXES[m[2].lower()]
    if not isfinite(value):
        raise ValueError("Circuit values must be finite.")
    return value


def _source(text: str) -> tuple[str, tuple[float, ...]]:
    wave = re.fullmatch(r"(PWL|SIN)\s*\(([^()]*)\)", text, re.I)
    if wave is None:
        tokens = re.sub(r"^DC\s+", "", text, flags=re.I)
        return "dc", (_number(tokens),)
    values = tuple(map(_number, wave[2].replace(",", " ").split()))
    if wave[1].lower() == "pwl":
        t = values[::2]
        if len(values) < 4 or len(values) % 2 or t[0] != 0 or any(b <= a for a, b in zip(t, t[1:])):
            raise ValueError("PWL needs at least two time/value pairs, starting at 0 s with strictly increasing times.")
        return "pwl", values
    if not 3 <= len(values) <= 6 or values[2] <= 0 or any(v < 0 for v in values[3:5]):
        raise ValueError("Use SIN(offset peak frequency [delay [damping [phase_degrees]]]) with positive frequency.")
    return "sin", values + (0.,) * (6 - len(values))


def read_netlist(data: bytes) -> Circuit:
    """Read an RLC, V/I, .tran, .end circuit. Unknown elements and directives fail explicitly."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Supply a UTF-8 circuit netlist between 1 byte and 128 KiB.")
    try:
        lines = data.decode("utf-8-sig").strip().splitlines()
    except UnicodeError as exc:
        raise ValueError("Save the circuit netlist as UTF-8 plain text.") from exc
    if not lines:
        raise ValueError("The netlist is empty.")
    title = re.sub(r"^(?:\*\s*|\.title\s+)", "", lines[0].strip(), flags=re.I)
    # SPICE reserves line one for the title. Refuse an obvious missing-title circuit rather than dropping a device.
    first = lines[0].split()
    if first[0].startswith(".") and first[0].lower() != ".title":
        raise ValueError("A circuit title must precede all SPICE directives.")
    if (len(first) >= 4 and first[0][:1].upper() in "RLCVI" and
            (_NUMBER.fullmatch(first[3]) or first[3].upper().startswith(("PWL(", "SIN(", "DC")))):
        raise ValueError("Add a descriptive title on the first line before the circuit elements.")
    elements, names, nodes = [], set(), {"0": "0"}
    timing = None
    ended = False
    for number, raw in enumerate(lines[1:], 2):
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        tokens = line.split(maxsplit=3)
        try:
            if ended:
                raise ValueError("Unexpected record after .end.")
            tag = tokens[0].lower()
            if tag == ".end" and len(tokens) == 1:
                ended = True
                continue
            if tag == ".tran":
                if timing or len(tokens) != 3:
                    raise ValueError("Supply exactly one .tran record with timestep and stop time in seconds.")
                timing = tuple(map(_number, tokens[1:]))
                if not 0 < timing[0] <= timing[1] or _steps(timing[1], timing[0]) > MAX_STEPS:
                    raise ValueError("The .tran grid needs positive times and at most 10,000 primary steps.")
                continue
            if tag[0] not in "rlcvi" or len(tokens) != 4 or not all(_ID.fullmatch(t) for t in tokens[:3]):
                raise ValueError("Supported records are R, L, C, independent V/I, .tran and .end.")
            name, p, n, value = tokens
            if tag in names or p.casefold() == n.casefold():
                raise ValueError("Each element needs a unique ID and two distinct nodes.")
            names.add(tag)
            p = nodes.setdefault(p.casefold(), p)
            n = nodes.setdefault(n.casefold(), n)
            kind = tag[0].upper()
            if kind in "VI":
                waveform, values = _source(value)
            else:
                waveform, values = "constant", (_number(value),)
                if values[0] <= 0:
                    raise ValueError("R, L and C values must be strictly positive.")
            elements.append(Element(name, kind, p, n, waveform, values))
            if len(elements) > MAX_ELEMENTS or len(nodes)-1 > MAX_NODES:
                raise ValueError("The interactive circuit supports up to 64 nonreference nodes and 128 elements.")
        except ValueError as exc:
            raise ValueError(f"Line {number}: {exc}") from exc
    if not ended or not timing or not elements or not any("0" in (e.positive, e.negative) for e in elements):
        raise ValueError("Include a circuit referenced to node 0, .tran timestep stop, and .end.")
    return Circuit(title, sha256(data).hexdigest(), tuple(list(nodes.values())[1:]), tuple(elements), *timing)


def source_pulse(data: bytes, source: str, start_s: float, clear_s: float, ramp_s: float, level: float) -> bytes:
    """Add a finite-edge pulse in volts or amps to one DC/PWL source and return a derived netlist."""
    circuit = read_netlist(data)
    element = next((item for item in circuit.elements if item.name == source), None)
    if element is None or element.waveform not in {"dc", "pwl"}:
        raise ValueError("Choose an independent DC or PWL voltage or current source from this netlist.")
    stop_s = clear_s + ramp_s
    if (not all(isfinite(x) for x in (start_s, clear_s, ramp_s, level, stop_s)) or level == 0 or
            not 0 <= start_s < start_s + ramp_s <= clear_s < stop_s <= circuit.duration_s):
        raise ValueError("Set a nonzero pulse and positive ramps fitting between the start, return time and netlist stop.")
    times = sorted({0., start_s, start_s + ramp_s, clear_s, stop_s,
                    *(element.values[::2] if element.waveform == "pwl" else ())})
    baseline = element.evaluate(np.array(times))
    pulse = np.interp(times, [start_s, start_s + ramp_s, clear_s, stop_s], [0., level, level, 0.])
    pairs = " ".join(f"{t:.17g} {v:.17g}" for t, v in zip(times, baseline + pulse, strict=True))
    lines = data.decode("utf-8-sig").splitlines()
    for i in range(1, len(lines)):
        tokens = lines[i].split(maxsplit=3)
        if tokens and tokens[0] == source:
            lines[i] = f"{source} {element.positive} {element.negative} PWL({pairs})"
            break
    derived = ("\n".join(lines) + "\n").encode()
    read_netlist(derived)
    return derived


@dataclass
class _System:
    incidence: np.ndarray
    g: csc_matrix
    d: csc_matrix
    r: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    i: np.ndarray
    values: np.ndarray
    constrained_storage: bool


def _assemble(circuit: Circuit) -> _System:
    parts = circuit.elements
    nodes = {name: pos for pos, name in enumerate(circuit.nodes)}
    a = np.zeros((len(nodes), len(parts)))
    for j, part in enumerate(parts):
        if part.positive != "0":
            a[nodes[part.positive], j] = 1
        if part.negative != "0":
            a[nodes[part.negative], j] = -1
    r, l, c, v, i = [np.array([j for j, e in enumerate(parts) if e.kind == kind], dtype=int) for kind in "RLCVI"]
    val = np.array([p.values[0] for p in parts])
    n, n_l = len(nodes), len(l)
    size = n + n_l + len(v)
    g, d = np.zeros((size, size)), np.zeros((size, size))
    g[:n, :n] = (a[:, r] / val[r]) @ a[:, r].T
    g[:n, n:] = a[:, np.r_[l, v]]
    g[n:, :n] = g[:n, n:].T
    d[:n, :n] = (a[:, c] * val[c]) @ a[:, c].T
    d[n:n+n_l, n:n+n_l] = -np.diag(val[l])
    def incidence_rank(columns: np.ndarray) -> int:
        return int(np.linalg.matrix_rank(a[:, columns])) if len(columns) else 0

    # A loop of C/V parts containing a voltage source, or a cutset of L/I parts
    # containing an inductor, constrains a stored quantity algebraically. Its
    # conjugate channel can jump immediately when an imposed source slope changes.
    rcv = np.r_[r, c, v]
    constrained = (incidence_rank(np.r_[c, v]) < incidence_rank(c) + len(v)
                   or incidence_rank(rcv) < incidence_rank(np.r_[rcv, l]))
    return _System(a, csc_matrix(g), csc_matrix(d), r, l, c, v, i, val, constrained)


def _partition(circuit: Circuit) -> list[tuple[float, float, int]]:
    bounds = {0., circuit.duration_s}
    for e in circuit.elements:
        points = e.values[::2] if e.waveform == "pwl" else (e.values[3],) if e.waveform == "sin" else ()
        bounds.update(x for x in points if 0 < x < circuit.duration_s)
    bounds = sorted(bounds)
    intervals = [(a, b, _steps(b-a, circuit.timestep_s)) for a, b in zip(bounds, bounds[1:])]
    if sum(n for _, _, n in intervals) > MAX_STEPS:
        raise ValueError("Source breakpoints increase this run beyond the 10,000-step interactive limit.")
    return intervals


def _simulate(circuit: Circuit, sys: _System, intervals: list, refine: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(circuit.nodes)
    time = np.r_[0., np.concatenate([np.linspace(a, b, refine*k+1)[1:] for a, b, k in intervals])]
    rhs = np.zeros((len(time), sys.g.shape[0]))
    amps = np.zeros((len(time), len(circuit.elements)))
    for j in sys.i:
        amps[:, j] = circuit.elements[j].evaluate(time)
        rhs[:, :n] -= amps[:, j, None] * sys.incidence[:, j]
    for k, j in enumerate(sys.v):
        rhs[:, n+len(sys.l)+k] = circuit.elements[j].evaluate(time)
    state = np.empty_like(rhs)
    try:
        state[0] = splu(sys.g).solve(rhs[0])
    except RuntimeError as exc:
        raise ValueError("No unique DC operating point. Check the ground return, floating nodes, parallel ideal voltage sources and inductor loops.") from exc
    offset = 0
    for a, b, count in intervals:
        steps = count * refine
        h = (b-a) / steps
        if h <= 0 or not np.all(np.diff(time[offset:offset+steps+1]) > 0):
            raise ValueError("Time spacing is below floating-point resolution.")
        if sys.constrained_storage:
            # BDF2 differentiates prescribed capacitor voltages (or inductor currents)
            # directly. Trapezoid alone would leave a nondecaying alternating error
            # when a PWL slope changes. Restart the multistep history at every break.
            storage = sys.d / h
            first = splu(sys.g + storage)
            second = splu(sys.g + 1.5*storage)
            for j in range(offset + 1, offset + steps + 1):
                if j == offset + 1:
                    history = state[j-1]
                    state[j] = first.solve(rhs[j] + storage @ history)
                    derivative = (state[j] - history) / h
                else:
                    history = 2*state[j-1] - 0.5*state[j-2]
                    state[j] = second.solve(rhs[j] + storage @ history)
                    derivative = (1.5*state[j] - history) / h
                amps[j, sys.c] = sys.values[sys.c] * (derivative[:n] @ sys.incidence[:, sys.c])
        else:
            storage = (2. / h) * sys.d
            k = storage - sys.g
            factor = splu(storage + sys.g)
            for j in range(offset + 1, offset + steps + 1):
                state[j] = factor.solve(k @ state[j-1] + rhs[j-1] + rhs[j])
                dv = state[j, :n] - state[j-1, :n]
                amps[j, sys.c] = (2. / h) * sys.values[sys.c] * (dv @ sys.incidence[:, sys.c]) - amps[j-1, sys.c]
        offset += steps
    volts = state[:, :n]
    amps[:, sys.r] = (volts @ sys.incidence[:, sys.r]) / sys.values[sys.r]
    amps[:, np.r_[sys.l, sys.v]] = state[:, n:]
    return time, volts, amps


def _energy_balance(sys: _System, time: np.ndarray, volts: np.ndarray, amps: np.ndarray) -> dict:
    """Check electromagnetic energy balance using midpoint integrated terminal powers."""
    branch_v = volts @ sys.incidence
    stored = 0.5 * (branch_v[:, sys.c]**2 @ sys.values[sys.c] + amps[:, sys.l]**2 @ sys.values[sys.l])
    mid_i = 0.5 * (amps[1:] + amps[:-1])
    sources = np.r_[sys.v, sys.i]
    supply_v = 0.5 * (branch_v[1:, sources] + branch_v[:-1, sources])
    dt = np.diff(time)
    delivered = np.cumsum(-np.sum(supply_v * mid_i[:, sources], axis=1) * dt)
    losses = np.cumsum((mid_i[:, sys.r]**2 @ sys.values[sys.r]) * dt)
    error = delivered - losses - (stored[1:] - stored[0])
    return {"initial_stored_j": float(stored[0]), "final_stored_j": float(stored[-1]),
            "source_delivered_j": float(delivered[-1]), "resistor_loss_j": float(losses[-1]),
            "max_balance_error_j": float(np.max(np.abs(error)))}


def run_transient(circuit: Circuit) -> tuple[dict, pd.DataFrame]:
    """Solve a DC-initialized RLC network at two step sizes and return source-aligned instantaneous channels."""
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            sys = _assemble(circuit)
            intervals = _partition(circuit)
            t, volts, amps = _simulate(circuit, sys, intervals, 1)
            tf, vf, af = _simulate(circuit, sys, intervals, 2)
            if not (np.isfinite(vf).all() and np.isfinite(af).all() and np.isfinite(volts).all() and np.isfinite(amps).all()):
                raise ValueError("Nonfinite waveform. Review circuit conditioning and timestep.")
            if not np.array_equal(t, tf[::2]):
                raise ValueError("Internal refinement grids do not share their sample times.")
            delta_v = float(np.max(np.abs(vf[::2] - volts)))
            delta_i = float(np.max(np.abs(af[::2] - amps)))
            kcl = float(np.max(np.abs(af @ sys.incidence.T)))
            energy = _energy_balance(sys, tf, vf, af)
        except RuntimeError as exc:
            raise ValueError("Transient matrix factorization failed. Review source and reactive-element connections.") from exc
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            raise ValueError("Unrepresentable circuit values or timestep. Review the netlist units and magnitudes.") from exc
    warnings = []
    if kcl > 1e-8 * max(1e-9, float(np.max(np.abs(af)))):
        warnings.append("Nodal current imbalance is large relative to circuit current. Review conditioning and timestep.")
    for element in circuit.elements:
        if element.waveform == "sin" and element.values[3] < circuit.duration_s:
            per_period = 1. / (element.values[2] * np.diff(tf).max())
            if per_period < 2.:
                raise ValueError(f"{element.name}: output time grid cannot resolve the source frequency. Reduce .tran timestep.")
            if per_period < 20.:
                warnings.append(f"{element.name}: only {per_period:.1f} samples per source cycle at the largest output step. Review step refinement.")
    frame = pd.DataFrame({"time_s": tf})
    voltage = pd.DataFrame(vf, columns=[f"V({name}) [V]" for name in circuit.nodes])
    current = pd.DataFrame(af, columns=[f"I({e.name}) [A]" for e in circuit.elements])
    frame = pd.concat([frame, voltage, current], axis=1)
    meta = dict(title=circuit.title, source_sha256=circuit.digest, engine="AEGLab modified nodal analysis",
                integration_method="BDF2 with backward Euler at source breakpoints" if sys.constrained_storage else "implicit trapezoidal",
                engine_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), scipy_version=scipy.__version__,
                computed_at_utc=datetime.now(timezone.utc).isoformat(), initialization="DC operating point at source values at t=0; inductors shorted, capacitors open",
                node_reference="node 0", current_orientation="from first to second netlist node",
                channels="instantaneous volts and amperes", source_timestep_s=circuit.timestep_s,
                duration_s=circuit.duration_s, actual_max_step_s=float(np.diff(tf).max()),
                samples=len(tf), solver_device="CPU", warnings=warnings, source_breakpoints_s=[p[1] for p in intervals[:-1]],
                max_timestep_difference_v=delta_v, max_timestep_difference_a=delta_i, max_abs_kcl_residual_a=kcl,
                energy_balance=energy)
    return meta, frame


def demo_reference(frame: pd.DataFrame) -> dict:
    """Compare the exact bundled finite-ramp series RLC response and the reported sampled waveform."""
    t = frame.time_s.to_numpy()
    resistance, inductance, capacitance, vstep = 4., 0.01, 10e-6, 1000.
    start, rise = 0.5e-3, 50e-6
    alpha = resistance/(2*inductance)
    omega = np.sqrt(1/(inductance*capacitance) - alpha**2)
    pole = -alpha + 1j*omega
    gain = 1 - 1j*alpha/omega

    def step(s: np.ndarray) -> np.ndarray:
        return 1 - np.real(gain * np.exp(pole*np.maximum(s, 0.)))

    def integral(s: np.ndarray) -> np.ndarray:
        z = np.maximum(s, 0.)
        return z - np.real(gain * np.expm1(pole*z) / pole)

    actual_v = vstep / rise * (integral(t-start) - integral(t-start-rise))
    actual_i = capacitance * vstep / rise * (step(t-start) - step(t-start-rise))
    return {"reference": "Closed-form underdamped series RLC finite-ramp response",
            "peak_capacitor_voltage_v": float(actual_v.max()),
            "peak_current_a": float(np.max(np.abs(actual_i))),
            "max_voltage_error_v": float(np.max(np.abs(frame["V(bank) [V]"] - actual_v))),
            "max_current_error_a": float(np.max(np.abs(frame["I(L1) [A]"] - actual_i)))}
