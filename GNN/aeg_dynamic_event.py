"""Read a bounded, declarative three-phase fault sequence from a PSS®E response file."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from io import StringIO
from math import isfinite
from pathlib import Path
import re
import tokenize

FAULT_START_S = 1.0
END_S = 12.0


@dataclass(frozen=True)
class DynamicFault:
    """Source bus, absolute times in seconds and positive-sequence fault impedance on the RAW MVA base."""

    bus: int
    start_s: float
    clear_s: float
    stop_s: float
    rf_pu: float
    xf_pu: float

    def validate(self, buses: set[int]) -> None:
        """Validate the numerical event and the bounded ANDES study window."""
        if self.bus not in buses:
            raise ValueError(f"Fault bus {self.bus} is absent from the RAW case.")
        if not all(isfinite(x) for x in (self.start_s, self.clear_s, self.stop_s, self.rf_pu, self.xf_pu)):
            raise ValueError("The fault settings must be finite.")
        duration = self.clear_s - self.start_s
        if not (0 < self.start_s < self.clear_s < self.stop_s <= 30 and 0.01 - 1e-12 <= duration <= 0.5 + 1e-12):
            raise ValueError("Use one fault lasting 0.01–0.50 s, starting after 0 s and clearing before a stop time up to 30 s.")
        if self.rf_pu < 0 or self.xf_pu < 0 or abs(complex(self.rf_pu, self.xf_pu)) == 0:
            raise ValueError("ANDES requires a finite, nonzero passive fault impedance.")


def read_idv(data: bytes, base_mva: float, buses: set[int]) -> DynamicFault:
    """Translate RUN/three-phase bus fault/RUN/clear/RUN only, rejecting every other command."""
    if not isinstance(data, bytes) or not 0 < len(data) <= 64 * 1024:
        raise ValueError("Choose a nonempty dynamic-event IDV up to 64 KiB.")
    if not isfinite(base_mva) or base_mva <= 0:
        raise ValueError("The RAW case must have a positive finite MVA base.")
    rows = []
    for line in data.decode("utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("@!"):
            # Remove only one optional batch statement terminator. Embedded commands fail closed.
            if re.search(r",\s*(?:,|;?$)", line):
                raise ValueError("Supply explicit IDV fields, including RUN output controls.")
            tokens = re.split(r"[,\s]+", line.removesuffix(";").strip())
            rows.append((tokens[0].upper(), tokens[1:]))
    expected = ["BAT_RUN", "BAT_DIST_BUS_FAULT", "BAT_RUN", "BAT_DIST_CLEAR_FAULT", "BAT_RUN"]
    if [cmd for cmd, _ in rows] != expected:
        raise ValueError("Supported IDV order: BAT_RUN, BAT_DIST_BUS_FAULT, BAT_RUN, BAT_DIST_CLEAR_FAULT, BAT_RUN. "
                         "Use PSS®E for additional events or commands.")
    times = []
    for _, args in rows[::2]:
        if len(args) != 5 or args[0] != "0" or any(not s.isdecimal() for s in args[2:]):
            raise ValueError("Use BAT_RUN 0, end_time_s, print_interval, write_interval, plot_interval.")
        times.append(float(args[1]))
    fields = rows[1][1]
    if len(fields) != 5 or not fields[0].isdecimal() or fields[1] != "1" or float(fields[2]) != 0:
        raise ValueError("Use a numbered source bus, units 1 (MVA admittance) and BASEKV 0 on the matched RAW base.")
    if rows[3][1] != ["1"]:
        raise ValueError("The single active fault must be cleared with BAT_DIST_CLEAR_FAULT 1.")
    conductance, susceptance = map(float, fields[3:])
    y = complex(conductance, susceptance)
    if not all(isfinite(v) for v in (conductance, susceptance)) or not y:
        raise ValueError("The fault admittance must be finite and nonzero.")
    z = base_mva / y
    event = DynamicFault(int(fields[0]), *times, z.real, z.imag)
    event.validate(buses)
    return event


def _literal_number(node: ast.expr) -> str:
    sign = ""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = "-" if isinstance(node.op, ast.USub) else ""
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        raise ValueError("Use numeric literals in each psspy event call. Expressions and variables require native PSS®E.")
    return sign + str(node.value)


def read_psse_event(filename: str, data: bytes, base_mva: float, buses: set[int]) -> DynamicFault:
    """Read a single numeric IDV or psspy fault excerpt as data. No uploaded Python is executed."""
    ext = Path(filename).suffix.lower()
    if ext == ".idv":
        return read_idv(data, base_mva, buses)
    if ext != ".py" or not isinstance(data, bytes) or not 0 < len(data) <= 64 * 1024:
        raise ValueError("Choose one nonempty PSS®E .idv or .py event up to 64 KiB.")
    source = data.decode("utf-8-sig")
    try:
        for index, _ in enumerate(tokenize.generate_tokens(StringIO(source).readline)):
            if index >= 256:
                raise ValueError("The Python event must contain only the five numeric psspy calls.")
        statements = ast.parse(source, mode="exec").body
    except (SyntaxError, tokenize.TokenError) as exc:
        raise ValueError("The Python event has invalid syntax.") from exc
    if statements and isinstance(statements[0], ast.Import):
        imports = statements.pop(0).names
        if len(imports) != 1 or imports[0].name != "psspy" or imports[0].asname:
            raise ValueError("Only an optional leading 'import psspy' declaration is recognized.")
    methods = {"run": "BAT_RUN", "dist_bus_fault": "BAT_DIST_BUS_FAULT", "dist_clear_fault": "BAT_DIST_CLEAR_FAULT"}
    if len(statements) != 5:
        raise ValueError("Provide exactly five psspy event calls. Initialization, other actions and automation require native PSS®E.")
    rows = []
    for statement in statements:
        call = statement.value if isinstance(statement, ast.Expr) else None
        if (not isinstance(call, ast.Call) or call.keywords or not isinstance(call.func, ast.Attribute)
                or not isinstance(call.func.value, ast.Name) or call.func.value.id != "psspy" or call.func.attr not in methods):
            raise ValueError("Only positional psspy.run, dist_bus_fault and dist_clear_fault calls are supported.")
        args = call.args
        if call.func.attr == "dist_bus_fault":
            if len(args) != 4 or not isinstance(args[3], (ast.List, ast.Tuple)) or len(args[3].elts) != 2:
                raise ValueError("Use psspy.dist_bus_fault(bus, units, basekv, [conductance, susceptance]).")
            args = [*args[:3], *args[3].elts]
        rows.append(methods[call.func.attr] + " " + ",".join(_literal_number(arg) for arg in args))
    return read_idv("\n".join(rows).encode("ascii"), base_mva, buses)
