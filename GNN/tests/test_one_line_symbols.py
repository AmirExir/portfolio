"""Verify source identities, electrical symbols and result labels on AEGLab one-lines."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from GNN.aeg_case import load_demo
from GNN.aeg_workspace import Workspace
from GNN.network_drawing import network_figure


def draw(ws: Workspace, equipment: pd.DataFrame | None = None) -> go.Figure:
    """Build the same source-identified figure used by the live workspace."""
    buses, branches = ws.diagram()
    return network_figure(buses, branches, center_bus=ws.focus_bus, focused_branch=ws.focus_branch,
                          geographic=False, labels=True, selectable=True,
                          equipment=ws.case.equipment if equipment is None else equipment)


class SchematicTests(unittest.TestCase):
    def test_public_one_line_renders_without_webgl_and_preserves_ids(self) -> None:
        ws = Workspace(load_demo("ieee14"))
        ws.execute("all")
        ws.execute("run_ac")
        figure = draw(ws)
        self.assertEqual({t.type for t in figure.data}, {"scatter"})
        traces = {t.name: t for t in figure.data}
        self.assertTrue({"Busbars", "Transformer windings", "Generator", "Load", "Shunt", "Reference source"} <= traces.keys())
        visible_ids = {str(uid) for t in figure.data if t.customdata is not None for uid in t.customdata}
        self.assertEqual(visible_ids, set(ws.case.equipment.equipment_id))
        self.assertEqual(set(traces["Circuit inspection"].customdata), set(ws.case.branches.branch_id))
        labels = [label for t in figure.data if t.mode == "markers+text" for label in t.text]
        self.assertEqual(len(labels), 14)
        self.assertTrue(all(" pu" in label for label in labels))
        np.testing.assert_array_equal(ws.case.equipment.in_service, np.ones(len(visible_ids), dtype=bool))

    def test_switches_and_working_state_are_source_identified(self) -> None:
        ws = Workspace(load_demo("cigre_mv"))
        ws.execute("all")
        items = ws.case.equipment.copy()
        switches = items[items.pp_table.eq("switch")]
        off = switches[~switches.in_service].iloc[0].equipment_id
        # Include a bus-bus disconnect with two distinct source terminals in the drawing fixture.
        bridge = switches.iloc[:1].copy()
        bridge["equipment_id"], bridge["branch_id"], bridge["in_service"] = "switch:test-tie", None, False
        ends = ws.case.buses.bus_id.iloc[:2].tolist()
        bridge["bus_id"], bridge["from_bus"], bridge["to_bus"] = ends[0], ends[0], ends[1]
        items = pd.concat([items, bridge], ignore_index=True)
        device = items.loc[items.pp_table.eq("load"), "equipment_id"].iloc[0]
        items["working_in_service"] = items.in_service
        items.loc[items.equipment_id.eq(device), "working_in_service"] = False
        fig = draw(ws, items)
        traces = {t.name: t for t in fig.data}
        contacts = traces["Switch inspection"]
        statuses = dict(zip(contacts.customdata, contacts.hovertext))
        self.assertIn("Open", statuses[off])
        self.assertIn("Open", statuses["switch:test-tie"])
        self.assertEqual(set(contacts.customdata), {*switches.equipment_id, "switch:test-tie"})
        attached = traces["Equipment inspection"]
        self.assertIn("Out of service", dict(zip(attached.customdata, attached.hovertext))[device])
        items.loc[items.equipment_id.eq(off), "working_in_service"] = True
        changed = next(t for t in draw(ws, items).data if t.name == "Switch inspection")
        self.assertIn("Closed", dict(zip(changed.customdata, changed.hovertext))[off])

    def test_isolated_focus_fits_source_bus_and_devices(self) -> None:
        ws = Workspace(load_demo("ieee14"))
        ws.execute("focus_bus", bus_id=2)
        fig = draw(ws)
        attached = next(t for t in fig.data if t.name == "Equipment inspection")
        items = ws.case.equipment
        expected = items[items.bus_id.eq(2).fillna(False) & items.pp_table.isin(["gen", "load"])]
        self.assertEqual(set(attached.customdata), set(expected.equipment_id))
        for axis in ("x", "y"):
            low, high = fig.layout[axis + "axis"].range
            self.assertLess(low, high)
            self.assertTrue(all(low <= v <= high for v in getattr(attached, axis)))
