"""Run the multipage case workbench and its private-file handling against the packaged study cases."""
import json
import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from GNN.case_exchange import ASPEN_DEMO, circuit_neighborhood, inspect_upload


PROJECT = Path(__file__).resolve().parents[1]


class WorkbenchTests(TestCase):
    def test_bundled_vendor_routes_and_replay(self) -> None:
        app = AppTest.from_file(str(PROJECT / "app_streamlit_gnn_powergrid.py"), default_timeout=60).run()
        self.assertIn("Open the vendor case workbench", [link.proto.label for link in app.get("page_link")])
        app.switch_page("pages/6_Case_workbench.py").run()
        for fmt, counts in (("epc", (2007, 3043)), ("pwb", (2007, 3043)), ("aux", (2000, 3206)), ("olx", (4, 4))):
            with self.subTest(fmt=fmt):
                app.selectbox[0].select(fmt).run()
                self.assertFalse(app.exception or app.error, [el.value for el in app.error])
                self.assertEqual(tuple(int(x.value.replace(",", "")) for x in app.metric[:2]), counts)
                self.assertEqual(len(app.get("graphviz_chart")), 1)
                if fmt in {"epc", "aux", "pwb"}:
                    app.checkbox[0].check().run()
                    self.assertFalse(app.exception or app.error, [el.value for el in app.error])
                    self.assertTrue(app.success)
        self.assertTrue(any("OLX" in el.value for el in app.caption))

    def test_private_import_and_invalid_changed_case(self) -> None:
        data = ASPEN_DEMO.read_bytes()
        result = inspect_upload("olx", data, replay=False, frequency_hz=60)
        self.assertEqual(len(result["buses"]), 4)
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            inspect_upload("olx", b"not an OLX case", replay=False, frequency_hz=60)
        with patch.dict(os.environ, {"GNN_ENABLE_CASE_UPLOAD": "1"}):
            app = AppTest.from_file(str(PROJECT / "pages/6_Case_workbench.py"), default_timeout=20).run()
            app.radio[0].set_value("My case").run()
            self.assertEqual(len(app.get("file_uploader")), 1)
            self.assertFalse(app.metric)

    def test_source_neighborhood_preserves_ids_and_parallel_circuits(self) -> None:
        result = inspect_upload("olx", ASPEN_DEMO.read_bytes(), replay=False, frequency_hz=60)
        buses, branches = pd.DataFrame(result["buses"]), pd.DataFrame(result["branches"])
        parallel = branches[branches.kind == "LINE"]
        fig, visible, neighbors = circuit_neighborhood(buses, branches, parallel.iloc[0].from_bus)
        self.assertTrue(set(parallel.branch_id).issubset(visible.branch_id))
        self.assertGreater(neighbors, 0)
        self.assertIn("style=dashed", fig)
        self.assertEqual(fig.count(" -- "), len(visible))
