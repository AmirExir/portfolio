"""Round-trip the original PL/QL records in modern PSS®E text and JSON exchanges."""
import gzip
import json
from pathlib import Path
import unittest

import powerio

from GNN.aeg_modern_loads import export_modern_loads
from GNN.aeg_psse_inventory import inspect_modern_case

DEMO = Path(__file__).resolve().parents[1] / "demo"


class ModernLoadCopyTests(unittest.TestCase):
    def test_public_texas_case_exact_record_edits_across_all_three_formats(self) -> None:
        original = gzip.decompress((DEMO / "powerworld/Texas2000_June2016.m.gz").read_bytes())
        network = powerio.parse(original, format="matpower")
        for format_name, suffix in [("psse34", "raw"), ("psse35", "raw"), ("psse-rawx", "rawx")]:
            with self.subTest(format_name=format_name):
                source = powerio.emit(network, format_name).text.encode()
                filename = "public." + suffix
                updated = export_modern_loads(filename, source, {(2, "1"): {"p_mw": 258.1475963, "q_mvar": -67.8941625}})
                parsed = inspect_modern_case(filename, updated)
                self.assertEqual((len(parsed["buses"]), len(parsed["branches"]), len(parsed["loads"])), (2007, 3043, 1413))
                self.assertEqual(parsed["loads"][0], dict(bus_id=2, load_id="1", source_status=1,
                                                           p_mw=258.1475963, q_mvar=-67.8941625))
                # Every byte outside those two source number tokens is identical.
                self.assertEqual(updated.replace(b"258.1475963", b"249.85").replace(b"-67.8941625", b"71.21"), source)
                independent = powerio.parse(updated, format="psse-rawx" if suffix == "rawx" else "psse").value.loads
                self.assertEqual((independent[0]["p"], independent[0]["q"]), (258.1475963, -67.8941625))

    def test_rawx_preserves_field_order_zip_terms_and_compression(self) -> None:
        network = powerio.parse((DEMO / "psse/three_bus.raw").read_bytes(), format="psse")
        root = json.loads(powerio.emit(network, "psse-rawx").text)
        load = root["network"]["load"]
        load["fields"].reverse()
        for row in load["data"]:
            row.reverse()
        j = load["fields"].index("ip")
        load["data"][0][j] = 0.6
        second = list(load["data"][0])
        second[load["fields"].index("loadid")] = "L2"
        load["data"].append(second)
        original = ("\ufeff" + json.dumps(root, ensure_ascii=True, indent="\t") + "\r\n").encode()
        source = gzip.compress(original, mtime=0)
        self.assertEqual(export_modern_loads("T.rawx.gz", source, {(330, "L1"): {"q_mvar": 18.0}}), source)
        output = export_modern_loads("T.rawx.gz", source, {(330, "L1"): {"q_mvar": -19.2367}})
        updated = gzip.decompress(output)
        self.assertEqual(updated.replace(b"-19.2367", b"18.0"), original)
        restored = inspect_modern_case("T.rawx", updated)
        self.assertEqual([(r["load_id"], r["q_mvar"]) for r in restored["loads"]],
                         [("L1", -19.2367), ("L2", 18.)])
        self.assertEqual(json.loads(updated)["network"]["load"]["data"][0][j], 0.6)
        for edits in [{(330, "XX"): {"q_mvar": 2}}, {(330, "L1"): {"pl": 2}},
                      {(330, "L1"): {"p_mw": float("nan")}}, {(330, "L1"): {"p_mw": True}}]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                export_modern_loads("T.rawx", original, edits)
