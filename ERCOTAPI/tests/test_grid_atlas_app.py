"""Streamlit smoke tests for the packaged regional Grid Atlas view."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ERCOTAPI import ercotapi, grid_atlas_chart


APP_PATH = Path(__file__).parents[1] / "ercotapi.py"


class GridAtlasAppTests(unittest.TestCase):
    def _rerun_filters(self, app: AppTest) -> None:
        # Streamlit 1.48 AppTest serializes button groups as lists, including
        # single-select pills. Keep each current selection as one whole label.
        for group in app.get("button_group"):
            if isinstance(group.value, str):
                group.set_value([group.value])
        app.run()
        self.assertFalse(app.exception, [error.message for error in app.exception])

    def _run_region(self, region_id: str | None = None) -> AppTest:
        app = AppTest.from_file(str(APP_PATH), default_timeout=60)
        app.query_params["view"] = "atlas"
        if region_id is not None:
            app.query_params["grid_region"] = region_id
        app.run(timeout=60)
        self.assertFalse(
            app.exception,
            [exception.message for exception in app.exception],
        )
        return app

    def test_grid_atlas_defaults_to_ercot_without_hiding_other_regions(self):
        app = self._run_region()
        chart = json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertEqual(
            chart["layout"]["map"]["style"],
            "https://tiles.openfreemap.org/styles/dark",
        )
        legend = chart["layout"]["legend"]
        self.assertLess(legend["y"], 0)
        self.assertEqual(legend["itemclick"], "toggle")
        self.assertEqual(legend["itemdoubleclick"], "toggleothers")
        self.assertEqual(legend["groupclick"], "toggleitem")
        traces = {trace["name"]: trace for trace in chart["data"]}
        self.assertIn("Approximate ISO/RTO footprint", traces)
        for name in ("Substation", "Autotransformer", *grid_atlas_chart.CONTEXT_LAYERS):
            self.assertIn(name, traces)
        self.assertEqual(traces["Lines · 345–499 kV"]["line"]["color"], "#39ce75")
        self.assertEqual(traces["Lines · 138–229 kV"]["line"]["color"], "#429afb")
        self.assertIn("Lines · Unknown voltage", traces)
        self.assertTrue(any(
            "13.8 kV" in (text or "") for text in traces["Lines · Below 69 kV"]["text"]
        ))
        plants = [trace for name, trace in traces.items() if name.startswith("Plant · ")]
        self.assertEqual(sum(len(trace["text"]) for trace in plants), 776)
        self.assertEqual(len({trace["marker"]["color"] for trace in plants}), len(plants))
        self.assertTrue(all(trace["marker"]["symbol"] == "circle" for trace in plants))
        self.assertTrue(all(trace["marker"]["sizemode"] == "diameter" for trace in plants))
        self.assertTrue(any("capacity (MW)" in text.value for text in app.markdown))
        region_group = next(
            group
            for group in app.get("button_group")
            if group.label == "Grid area"
        )

        self.assertEqual(app.query_params["grid_region"], ["ercot"])
        self.assertEqual(region_group.value, "ERCOT")
        self.assertEqual(
            [option.content for option in region_group.options],
            [
                "All U.S. & Canada",
                "ERCOT",
                "MISO",
                "PJM",
                "CAISO",
                "SPP",
                "NYISO",
                "ISO-NE",
                "Canada",
            ],
        )
        self.assertTrue(
            any(
                caption.value.startswith("ERCOT loaded from")
                for caption in app.caption
            )
        )
        unknown_voltage = next(
            checkbox
            for checkbox in app.checkbox
            if checkbox.label == "Include unknown voltage"
        )
        self.assertTrue(unknown_voltage.value)
        minimum_voltage = next(
            selectbox
            for selectbox in app.selectbox
            if selectbox.label == "Minimum voltage"
        )
        self.assertEqual(minimum_voltage.value, 0)
        self.assertEqual(
            [(metric.label, metric.value) for metric in app.metric],
            [
                ("Transmission lines", "4,544"),
                ("Power plants", "776"),
                ("Substations / transformers", "3,877"),
            ],
        )

    def test_filters_keep_inspection_sources_and_independent_line_search(self) -> None:
        payload = {
            "power_plants": [
                {
                    "name": name, "fuel": fuel, "capacity_mw": mw, "summer_mw": mw,
                    "source": "Fixture source", "source_url": "https://example.org/plant",
                    "period": "2025-02", "lat": 31, "lon": -98,
                }
                for name, fuel, mw in (
                    ("A", "Wind", 100), ("B", "Wind", 25), ("C", "Solar", 200),
                )
            ],
            "substations": [
                {"name": "Station", "max_voltage": None, "lat": 31, "lon": -99}
            ],
            "transmission_lines": [
                {"name": "Corridor", "voltage": kv, "paths": [[[-99, 31], [-98, 31]]]}
                for kv in (138, 345, None)
            ],
        }
        app = AppTest.from_string("from ERCOTAPI.ercotapi import main\nmain()", default_timeout=30)
        app.query_params["view"] = "atlas"
        with patch.object(ercotapi, "load_packaged_grid_region_cached", return_value=payload):
            app.run()
            self.assertFalse(app.exception)
            app.multiselect(key="grid_atlas_layers_ercot").set_value(["Power plant", "Substation"])
            app.checkbox(key="grid_atlas_unknown_voltage_v2_ercot").uncheck()
            app.selectbox(key="grid_atlas_minimum_voltage_v2_ercot").select(345)
            app.number_input(key="grid_atlas_capacity_ercot").set_value(100)
            app.selectbox(key="grid_atlas_fuel_ercot").select("Wind")
            self._rerun_filters(app)
            self.assertEqual([metric.value for metric in app.metric], ["1", "1", "0"])
            self.assertEqual(app.selectbox(key="grid_atlas_inspector_ercot").options, ["A · Power plant"])
            self.assertTrue(any("100.0 MW summer capacity" in text.value for text in app.markdown))
            self.assertTrue(any("Fixture source" in caption.value for caption in app.caption))
            self.assertTrue(any("2025-02" in caption.value for caption in app.caption))
            self.assertIn("https://example.org/plant", [link.url for link in app.get("link_button")])
            app.multiselect(key="grid_atlas_layers_ercot").set_value([])
            app.text_input(key="grid_atlas_search_ercot").set_value("345 kV")
            self._rerun_filters(app)
            chart = json.loads(app.get("plotly_chart")[0].proto.spec)
            self.assertEqual([trace["name"] for trace in chart["data"]], ["Lines · 345–499 kV"])
            self.assertTrue(any("No assets match" in message.value for message in app.info))

    def test_overview_filter_lists_all_market_filters_and_uses_local_shard(self):
        app = self._run_region("all")
        region_group = next(
            group
            for group in app.get("button_group")
            if group.label == "Grid area"
        )
        options = [option.content for option in region_group.options]

        self.assertEqual(
            options,
            [
                "All U.S. & Canada",
                "ERCOT",
                "MISO",
                "PJM",
                "CAISO",
                "SPP",
                "NYISO",
                "ISO-NE",
                "Canada",
            ],
        )
        self.assertEqual(
            [(metric.label, metric.value) for metric in app.metric],
            [
                ("Transmission lines", "22,202"),
                ("Power plants", "2,785"),
                ("Substations / transformers", "11,230"),
            ],
        )
        minimum_voltage = next(
            selectbox
            for selectbox in app.selectbox
            if selectbox.label == "Minimum voltage"
        )
        self.assertEqual(minimum_voltage.value, 0)
        self.assertTrue(
            any(
                "no bulk source, OpenAI, or embedding request" in caption.value
                for caption in app.caption
            )
        )
        self.assertNotIn(
            "Load public Texas grid",
            [button.label for button in app.button],
        )

    def test_canada_filter_preserves_unknown_voltage_reference_assets(self):
        app = self._run_region("canada")

        self.assertEqual(
            [(metric.label, metric.value) for metric in app.metric],
            [
                ("Transmission lines", "13,009"),
                ("Power plants", "1,125"),
                ("Substations / transformers", "4,538"),
            ],
        )
        unknown_voltage = next(
            checkbox
            for checkbox in app.checkbox
            if checkbox.label == "Include unknown voltage"
        )
        self.assertTrue(unknown_voltage.value)
        self.assertTrue(
            any("CanVec" in info.value and "through 2015" in info.value for info in app.info)
        )


if __name__ == "__main__":
    unittest.main()
