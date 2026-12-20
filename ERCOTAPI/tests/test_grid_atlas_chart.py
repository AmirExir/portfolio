"""Offline checks for Atlas geometry, units and visual encoding."""

from __future__ import annotations

import unittest

import pandas as pd
import plotly.graph_objects as go

from ERCOTAPI import grid_atlas_chart as chart
from ERCOTAPI.grid_atlas_builder import normalize_us_plants


class AtlasChartTests(unittest.TestCase):
    def test_capacity_uses_installed_then_summer_and_keeps_missing_unknown(self) -> None:
        plants = normalize_us_plants([
            {
                "geometry": {"type": "Point", "coordinates": [-99, 31]},
                "properties": {"Plant_Code": code, "Install_MW": installed, "Total_MW": summer},
            }
            for code, installed, summer in [(1, 400, 300), (2, None, 100), (3, None, None)]
        ])
        self.assertEqual([plant["capacity_mw"] for plant in plants], [400, 100, None])
        self.assertEqual(
            [chart.plant_capacity_label(plant) for plant in plants],
            ["400.0 MW installed", "100.0 MW summer capacity", "Capacity unavailable"],
        )
        self.assertEqual(chart.plant_capacity_label({**plants[0], "country": "CA"}), "400.0 MW capacity")
        points = pd.DataFrame(plants).assign(layer="Power plant", type="Wind", detail="Wind")
        fig = go.Figure()
        chart.add_infrastructure(fig, [], points)
        self.assertEqual(list(fig.data[0].marker.size), [5.2, 4.2, 3.2])
        self.assertEqual(chart.plant_diameter(10_000), 9.2)
        self.assertEqual(chart.plant_diameter(0), chart.plant_diameter(None))

    def test_voltage_bands_are_distinct_and_dont_invent_connections(self) -> None:
        lines = [
            {
                "voltage": kv, "paths": [[[-99, 31], [-98, 31]], [[-96, 32], [-95, 32]]],
                "voltage_source": "OpenStreetMap", "voltage_match_status": "OSM-suggested",
                "voltage_match_confidence": 0.95,
            }
            for kv in (13.8, 69, 138, 230, 345, 500, 765, None)
        ]
        fig = go.Figure()
        chart.add_infrastructure(fig, lines, pd.DataFrame(columns=["layer", "type"]))
        self.assertEqual(len({trace.line.color for trace in fig.data}), len(lines))
        self.assertEqual(chart.voltage_band(1000), "765+ kV")
        self.assertEqual(chart.voltage_band(500), "500–764 kV")
        self.assertEqual(chart.voltage_band(115), "69–137 kV")
        for unknown in (None, 0, -999999, float("nan"), "unknown"):
            self.assertEqual(chart.voltage_band(unknown), "Unknown voltage")
        for trace in fig.data:
            self.assertEqual(list(trace.lon), [-99, -98, None, -96, -95, None])
            self.assertIn("OSM-suggested · 95% confidence", trace.text[0])
        self.assertEqual(fig.data[0].name, "Lines · Unknown voltage")
        self.assertIn("Voltage unknown", fig.data[0].text[0])

