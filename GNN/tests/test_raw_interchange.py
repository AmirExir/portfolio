"""Check the declared RAW replay boundaries and the public 10-bus voltage comparison."""
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import unittest

from GNN.raw_interchange import SECTIONS, _check_subset, _source_records, solve_raw


def tiny_raw() -> bytes:
    """Build a self-contained v33 source for parser tests with a slash in its bus name."""
    data = {
        "bus": ["1,'Bus / A',230,3,1,1,1,1,0", "2,'B',230,1,1,1,1,1,0"],
        "load": ["2,'1',1,1,1,10,2,0,0,0,0,1"],
        "generator": ["1,'1',10,2,20,-20,1,0,100,0,0.2,0,0,1,1,100,50,0"],
        "branch": ["1,2,'1',.01,.05,0,30,40,50,0,0,0,0,1,1,0"],
    }
    lines = ["0,100,33,0,1,60", "Synthetic two-bus parser fixture", "Stationary operating point"]
    for section in SECTIONS:
        lines.extend(data.get(section, []))
        lines.append("0 / end")
    return ("\n".join([*lines, "Q"]) + "\n").encode()


class RawInterchangeTests(unittest.TestCase):
    def test_preflight_preserves_header_names_and_delimiters(self) -> None:
        info, tables = _source_records(tiny_raw())
        self.assertEqual(info, {"revision": 33, "base_mva": 100.0, "frequency_hz": 60.0})
        self.assertEqual(tables["bus"][0][1], "Bus / A")
        _check_subset(tables)
        with self.assertRaisesRegex(ValueError, "PTI32 or PTI33"):
            _source_records(tiny_raw().replace(b"100,33,", b"100,35,"))
        with self.assertRaisesRegex(ValueError, "terminator"):
            _source_records(tiny_raw().rstrip()[:-1])
        with self.assertRaisesRegex(ValueError, "FACTS"):
            data = tiny_raw().split(b"0 / end")
            data[SECTIONS.index("FACTS")] += b"1,'test'\n"
            _source_records(b"0 / end".join(data))

    def test_unsupported_controls_fail_before_solver_import(self) -> None:
        _, tables = _source_records(tiny_raw())
        tables["branch"][0][9] = "1"
        with self.assertRaisesRegex(ValueError, "terminal shunt"):
            _check_subset(tables)
        _, tables = _source_records(tiny_raw())
        tables["generator"][0][7] = "2"
        with self.assertRaisesRegex(ValueError, "locally"):
            _check_subset(tables)
        _, tables = _source_records(tiny_raw())
        tables["branch"][0][13] = "0"
        with self.assertRaisesRegex(ValueError, "connected to the swing"):
            _check_subset(tables)

    @unittest.skipUnless(find_spec("andes"), "requires GNN/requirements-dynamics.txt")
    def test_kundur_raw_converges_and_preserves_source_ids(self) -> None:
        import andes
        pycode = Path(sys.prefix) / "pycode"
        report = solve_raw(Path(andes.get_case("kundur/kundur.raw")), pycode if pycode.is_dir() else None)
        self.assertEqual(report["branch_count"], 15)
        self.assertEqual([r["bus_id"] for r in report["buses"]], list(range(1, 11)))
        self.assertLess(report["max_voltage_difference_from_raw_state_pu"], 1e-5)
        json.dumps(report, allow_nan=False)
