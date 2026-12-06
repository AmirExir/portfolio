"""Verify source numbering, parallel AC identities, modern RAWX fields and topology views."""
import json
from pathlib import Path
import unittest

import powerio

from GNN.aeg_psse_inventory import inspect_modern_case, modern_revision, source_schematic

SOURCE = Path(__file__).resolve().parents[1] / "demo" / "psse" / "three_bus.raw"


class ModernInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model = powerio.parse(SOURCE.read_bytes(), format="psse")
        cls.raw = {target: powerio.emit(model, target).text.encode()
                   for target in ("psse34", "psse35", "psse-rawx")}

    def test_two_text_revisions_and_json_keep_source_devices(self) -> None:
        for fmt, data in self.raw.items():
            with self.subTest(fmt=fmt):
                filename = "demo.rawx" if fmt == "psse-rawx" else "demo.raw"
                r = inspect_modern_case(filename, data)
                self.assertEqual(r["revision"], 34 if fmt == "psse34" else 35)
                self.assertEqual([b["bus_id"] for b in r["buses"]], [101, 205, 330])
                self.assertEqual([(a["from_bus"], a["to_bus"], a["circuit_id"]) for a in r["branches"]],
                                 [(101, 205, "A"), (101, 205, "B"), (205, 330, "T1")])
                self.assertEqual(r["loads"], [dict(bus_id=330, load_id="L1", p_mw=60, q_mvar=18, source_status=1)])
                dot, visible, count = source_schematic(r)
                self.assertEqual(visible, {101, 205, 330})
                self.assertEqual(count, 3)
                self.assertIn('label="Transformer T1"', dot)
                _, visible, count = source_schematic(r, circuit_index=0)
                self.assertEqual((visible, count), ({101, 205}, 1))
                self.assertEqual(source_schematic(r, bus=330, hops=2)[1], {101, 205, 330})
        self.assertIsNone(modern_revision("old.raw", SOURCE.read_bytes()))
        prefixed = b"@!IC,SBASE,REV,XFRRAT,NXFRAT,BASFRQ\n" + self.raw["psse35"]
        self.assertEqual(inspect_modern_case("prefixed.raw", prefixed)["loads"][0]["load_id"], "L1")

    def test_source_id_ambiguity_and_unverified_terminal_are_refused(self) -> None:
        raw = self.raw["psse35"].replace(b"101, 205, 'B'", b"101, 205, 'A'")
        with self.assertRaisesRegex(ValueError, "Duplicate|duplicate"):
            inspect_modern_case("parallel.raw", raw)
        with self.assertRaisesRegex(ValueError, "base case"):
            inspect_modern_case("delta.raw", b"1" + self.raw["psse35"][1:])
        # A label-less branch section loses its source IDs, even when a reader
        # can still infer its position in the file.
        raw = self.raw["psse35"].replace(b"BEGIN BRANCH DATA", b"BEGIN UNKNOWN DATA")
        with self.assertRaisesRegex(ValueError, "disagree"):
            inspect_modern_case("unknown.raw", raw)

    def test_rawx_field_order_and_single_source_bus_without_circuits(self) -> None:
        rawx = json.loads(self.raw["psse-rawx"])
        bus = rawx["network"]["bus"]
        bus["fields"].reverse()
        for row in bus["data"]:
            row.reverse()
        r = inspect_modern_case("reordered.rawx", json.dumps(rawx).encode())
        self.assertEqual([b["bus_id"] for b in r["buses"]], [101, 205, 330])
        minimal = {"network": {"caseid":rawx["network"]["caseid"], "bus":{**bus, "data":bus["data"][:1]}}}
        r = inspect_modern_case("single.rawx", json.dumps(minimal).encode())
        self.assertEqual(source_schematic(r)[1:], ({101}, 0))

    def test_three_winding_hub_and_parallel_circuit_selection(self) -> None:
        r = inspect_modern_case("study.raw", self.raw["psse35"])
        r["branches"] = [dict(kind="Transformer", from_bus=205, to_bus=101, third_bus=330,
                              circuit_id="X2", source_status=2)]
        dot, ids, count = source_schematic(r, circuit_index=0)
        self.assertEqual((ids, count), ({101, 205, 330}, 1))
        self.assertIn('label="Transformer X2"', dot)
        self.assertIn('b101 -- t0 [style=dashed', dot)
        self.assertIn('b330 -- t0 [style=solid', dot)

    def test_missing_invalid_and_offline_states(self) -> None:
        for kind in ("load", "acline", "transformer"):
            for value in (-1, None, 0):
                with self.subTest(kind=kind, source_status=value):
                    d = json.loads(self.raw["psse-rawx"])
                    t = d["network"][kind]
                    t["data"][0][t["fields"].index("stat")] = value
                    if value == 0:
                        r = inspect_modern_case("offline.rawx", json.dumps(d).encode())
                        key = "loads" if kind == "load" else "branches"
                        self.assertTrue(any(row["source_status"] == 0 for row in r[key]))
                    else:
                        with self.assertRaises(ValueError):
                            inspect_modern_case("invalid.rawx", json.dumps(d).encode())


if __name__ == "__main__":
    unittest.main()
