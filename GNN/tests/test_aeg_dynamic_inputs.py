"""Guard the engineering boundaries of the checked RAW/DYR dynamic conversion."""
from __future__ import annotations

from collections import Counter
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from GNN.aeg_dynamic_case import (
    INTERACTIVE_BUS_LIMIT, OFFLINE_BUS_LIMIT, OFFLINE_CIRCUIT_LIMIT, OFFLINE_MACHINE_LIMIT,
    OFFLINE_LOAD_LIMIT, OFFLINE_SHUNT_LIMIT,
    _check_dynamic_raw, _offline_budget, check_interactive_size, run_pair, validate_dyr,
)
from GNN.raw_interchange import _source_records
from GNN.tests.test_raw_interchange import tiny_raw

ANDES_READY = find_spec("andes") and (Path(sys.prefix) / "pycode/__init__.py").is_file()
DEMO = Path(__file__).resolve().parents[1] / "demo/psse"


class DynamicInputTests(unittest.TestCase):
    def test_oversize_default_stops_before_engine_and_offline_still_checks_models(self) -> None:
        check_interactive_size(150)
        self.assertEqual(INTERACTIVE_BUS_LIMIT, 150)
        more = range(3, 152)
        buses = "".join(f"{b},'B{b}',230,1,1,1,1,1,0\n" for b in more)
        lines = "".join(f"1,{b},'1',.01,.05,0,30,40,50,0,0,0,0,1,1,0\n" for b in more)
        parts = tiny_raw().split(b"0 / end")
        parts[0] += buses.encode()
        parts[4] += lines.encode()
        with TemporaryDirectory() as temp:
            raw, dyr = Path(temp) / "case.raw", Path(temp) / "case.dyr"
            raw.write_bytes(b"0 / end".join(parts))
            dyr.write_bytes(b"1 'GENCLS' 1 4 0 /")
            with self.assertRaisesRegex(ValueError, "150 source buses"):
                run_pair(raw, dyr, 2, 0.1, None)
            dyr.write_bytes(b"1 'GENCLS' 2 4 0 /")
            with self.assertRaisesRegex(ValueError, "identifier"):
                run_pair(raw, dyr, 2, 0.1, None, offline_tds=True)
            dyr.write_bytes(b"1 'GENCLS' 1 4 0 / 1 'TGOV1' 1 1 2 3 4 5 6 7 /")
            with self.assertRaisesRegex(ValueError, "GENCLS only"):
                run_pair(raw, dyr, 2, 0.1, None, offline_tds=True)

    def test_offline_trace_and_equipment_budgets(self) -> None:
        tables = dict(bus=[None] * OFFLINE_BUS_LIMIT, generator=[None] * OFFLINE_MACHINE_LIMIT,
                      branch=[None] * (OFFLINE_CIRCUIT_LIMIT - 1), transformer=[None] * 4, load=[None] * OFFLINE_LOAD_LIMIT)
        tables["fixed shunt"] = [None] * OFFLINE_SHUNT_LIMIT
        counts = Counter(GENCLS=OFFLINE_MACHINE_LIMIT)
        full = _offline_budget(tables, counts, 0.5, True)
        volts = _offline_budget(tables, counts, 0.5, False)
        self.assertEqual(full["columns"], 1 + 2 * (OFFLINE_BUS_LIMIT + OFFLINE_MACHINE_LIMIT))
        self.assertEqual(volts["columns"], 1 + OFFLINE_BUS_LIMIT)
        self.assertGreater(volts["max_rows"], full["max_rows"])
        with self.assertRaisesRegex(ValueError, "trace values"):
            _offline_budget(tables, counts, 12.0, False)
        for field in ("bus", "generator", "branch", "load", "fixed shunt"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "circuits"):
                _offline_budget({**tables, field: tables[field] + [None]}, counts, 0.5, True)

    @unittest.skipUnless(ANDES_READY, "requires ANDES and trusted generated code")
    def test_three_bus_offline_matches_default_with_and_without_states(self) -> None:
        import numpy as np
        args = DEMO / "three_bus.raw", DEMO / "three_bus.dyr", 330, 0.1, Path(sys.prefix) / "pycode"
        event = dict(start_s=0.1, stop_s=0.5)
        normal, reference = run_pair(*args, include_states=True, **event)
        self.assertEqual(sum(normal["eigenvalue_counts"].values()), 4)
        for states in (True, False):
            report, trace = run_pair(*args, offline_tds=True, include_states=states, **event)
            self.assertIsNone(report["eigenvalue_counts"])
            self.assertIsNone(report["modes"])
            self.assertFalse(report["recovery_window_complete"])
            self.assertTrue(report["simulation"]["initial_residual_check_passed"])
            self.assertEqual(trace.time_s.iloc[0], 0)
            self.assertEqual(trace.shape[1], len(reference.columns) if states else 4)
            np.testing.assert_allclose(trace.iloc[1:], reference[trace.columns], atol=1e-8, rtol=0)

    @unittest.skipUnless(ANDES_READY, "requires ANDES and trusted generated code")
    def test_early_fault_and_discarded_history(self) -> None:
        args = DEMO / "three_bus.raw", DEMO / "three_bus.dyr", 330, 0.1, Path(sys.prefix) / "pycode"
        event = dict(start_s=0.003, stop_s=0.3, offline_tds=True)
        _, trace = run_pair(*args, **event)
        self.assertLess(trace.bus_330_vm_pu.min(), 0.01)
        # Force the engine's storage reset to exercise the lost-prefix rejection.
        with patch("GNN.aeg_dynamic_case._offline_budget", return_value={"columns": 4, "max_rows": 12}):
            with self.assertRaisesRegex(RuntimeError, "storage limit"):
                run_pair(*args, **event)

    @unittest.skipUnless(ANDES_READY, "requires ANDES and trusted generated code")
    def test_original_wecc_179_against_independent_reference(self) -> None:
        import andes
        from GNN.tests.check_wecc_dynamics import check_stage
        directory = Path(andes.get_case("wecc/wecc.raw")).parent
        result = check_stage(directory, 1, Path(sys.prefix) / "pycode")
        self.assertEqual(result["budget"]["buses"], 179)
        self.assertTrue(result["passed"], result["max_errors"])

    def test_unsupported_exciter_switch(self) -> None:
        values = [".1"] * 16
        values[11] = "0"
        def source() -> bytes:
            return ("1 'GENCLS' 1 3 0 /\n1 'EXDC2' 1 " + " ".join(values) + " /").encode()
        self.assertEqual(validate_dyr(source(), {(1, "1")})["EXDC2"], 1)
        values[11] = "1"
        with self.assertRaisesRegex(ValueError, "Switch"):
            validate_dyr(source(), {(1, "1")})

    def test_reject_electrical_data_discarded_by_andes(self) -> None:
        _, tables = _source_records(tiny_raw())
        _check_dynamic_raw(tables)
        tables["generator"][0][12] = "0.1"
        with self.assertRaisesRegex(ValueError, "step-up transformer"):
            _check_dynamic_raw(tables)
        tables["generator"][0][12] = "0"
        tables["load"][0].extend(["1", "0", ".4", "0"])
        with self.assertRaisesRegex(ValueError, "distributed generation"):
            _check_dynamic_raw(tables)
