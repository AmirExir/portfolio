"""Regression checks for on-drawing AC values, units, source keys and independent layers."""
from dataclasses import replace
import unittest

from GNN.aeg_case import load_demo
from GNN.aeg_meter_ui import meter_caption
from GNN.aeg_workspace import Workspace
from GNN.network_drawing import network_figure
from GNN.one_line_meters import MeterLayers, branch_meter, bus_meter
from GNN.tests.desk_navigation import drawing_spec, go_to
from GNN.tests.test_aeg_workbench import open_workspace, widget


def metered(ws: Workspace, layers: MeterLayers, *, numbers: bool = True, atlas: bool = False):
    """Build a figure from the currently selected solve and working topology."""
    buses, circuits = ws.diagram()
    return network_figure(buses, circuits, center_bus=ws.focus_bus, focused_branch=ws.focus_branch,
                          geographic=atlas, labels=numbers, selectable=True, equipment=ws.working_equipment(include_readings=True),
                          meters=layers)


class LineMeterTests(unittest.TestCase):
    def test_detailed_labels_and_parallel_leaders_follow_the_view(self) -> None:
        ws = Workspace(load_demo("raw3"))
        ws.execute("run_ac")
        layers = MeterLayers(thermal=True, voltage=True, angle=True)
        fig = metered(ws, layers)
        labels = {uid: text for trace in fig.data if trace.mode == "markers+text"
                  for uid, text in zip(trace.customdata, trace.text)}
        for bus in ws.report["buses"]:
            expected = f"{bus['bus_id']}<br>V {100*bus['vm_pu']:.2f}%<br>∠ {bus['angle_degree']:+.2f}°"
            self.assertEqual(labels[bus["equipment_id"]], expected)
        meters = {a.name: a for a in fig.layout.annotations}
        pair = [meters["line:101:205:" + circuit] for circuit in ("A", "B")]
        self.assertTrue(all(a.ayref == "pixel" and not a.captureevents for a in pair))
        lower, upper = sorted(pair, key=lambda a: a.y)
        self.assertGreater(lower.ay, 0)
        self.assertLess(upper.ay, 0)
        self.assertIn("Ckt A<br>", pair[0].text)
        revision = fig.layout.xaxis.uirevision
        self.assertTrue(revision)
        self.assertEqual(revision, metered(ws, MeterLayers()).layout.yaxis.uirevision)
        ws.execute("focus_bus", bus_id=205)
        self.assertNotEqual(revision, metered(ws, layers).layout.xaxis.uirevision)

    def test_signed_ends_parallel_ids_and_independent_fields(self):
        ws = Workspace(load_demo("raw3"))
        all_layers = MeterLayers(True, True, True, True, "Both ends")
        self.assertFalse(metered(ws, all_layers).layout.annotations)
        ws.execute("run_ac")
        buses, circuits = ws.diagram()
        labels = {a.name: a.text for a in metered(ws, all_layers, numbers=False).layout.annotations}
        self.assertEqual(set(labels), set(circuits.branch_id))
        for source in ws.report["branches"]:
            text = labels[source["branch_id"]]
            for end in ["from", "to"]:
                self.assertIn(f"Bus {source[end+'_bus']} · {source['p_'+end+'_mw']:+.4g} MW / {source['q_'+end+'_mvar']:+.4g} Mvar", text)
            self.assertIn(f"{source['loading_percent']:.1f}% load", text)
        self.assertIn("Ckt A", labels["line:101:205:A"])
        self.assertIn("Ckt B", labels["line:101:205:B"])
        figure = metered(ws, MeterLayers(mvar=True, voltage=True, terminal="To bus"), numbers=False)
        text = next(a.text for a in figure.layout.annotations if a.name == "transformer:205:330:T1")
        self.assertIn("Bus 330", text)
        for hidden in ("MW", "load", "Bus 205"):
            self.assertNotIn(hidden, text)
        bus_labels = {s for t in figure.data if t.mode == "markers+text" for s in t.text}
        self.assertEqual(bus_labels, {f"V {v*100:.2f}%" for v in buses["AC voltage (pu)"]})

    def test_emergency_unrated_missing_and_invalidated_measurements(self):
        ws = Workspace(load_demo("raw3"))
        ws.set_limits(replace(ws.limits, post_rating="emergency"))
        ws.execute("run_contingencies", outages=["line:101:205:A"])
        layers = MeterLayers(thermal=True, voltage=True)
        labels = {a.name: a.text for a in metered(ws, layers).layout.annotations}
        self.assertNotIn("line:101:205:A", labels)
        circuit = next(r for r in ws.report["branches"] if r["branch_id"] == "line:101:205:B")
        self.assertEqual(circuit["rating_type"], "emergency")
        self.assertIn(f"{100*circuit['terminal_max_mva']/circuit['rating_mva']:.1f}% load", labels[circuit["branch_id"]])
        self.assertIn("emergency rating (2/3", meter_caption(ws, ws.diagram()[1], layers))
        ws.set_service("line:101:205:B", False)
        self.assertFalse(metered(ws, layers).layout.annotations)
        self.assertEqual(branch_meter({"AC loading (%)": None, "from_bus": 1}, layers, parallel=False), ())
        self.assertEqual(bus_meter({"bus_id": 77, "AC voltage (pu)": 0., "AC status": "Unavailable"}, False, layers), "")

    def test_geographic_labels_use_same_source_terminal(self):
        ws = Workspace(load_demo("mv_oberrhein"))
        ws.execute("grow")
        ws.execute("run_ac")
        assert ws.report["status"] == "converged"
        drawing = metered(ws, MeterLayers(mw=True, voltage=True, devices=True), numbers=False, atlas=True)
        traces = [t for t in drawing.data if t.name == "AC measurements"]
        self.assertTrue(traces)
        self.assertTrue(all(t.type == "scattermapbox" for t in traces))
        actual = {uid: label for trace in traces for uid, label in zip(trace.customdata, trace.text)}
        self.assertTrue(any(uid.startswith("bus:") and "Mvar" in label for uid, label in actual.items()))
        for branch in ws.report["branches"]:
            if branch["branch_id"] in actual:
                self.assertIn(f"Bus {branch['from_bus']}", actual[branch["branch_id"]])
                self.assertIn("MW", actual[branch["branch_id"]])

    def test_device_power_is_solved_signed_and_invalidated(self):
        ws = Workspace(load_demo("raw3"))
        layers = MeterLayers(devices=True)
        self.assertFalse(metered(ws, layers).layout.annotations)
        ws.execute("run_ac")
        readings = ws.report["device_bus_injections"]
        self.assertEqual(readings["load:330:L1"], {"p_mw": -60., "q_mvar": -18.})
        bus = next(r for r in ws.report["buses"] if r["bus_id"] == 330)
        shunt = readings["shunt:330:C1"]["q_mvar"]
        self.assertAlmostEqual(shunt, 5. * bus["vm_pu"]**2)
        trafo = next(r for r in ws.report["branches"] if r["branch_id"] == "transformer:205:330:T1")
        self.assertAlmostEqual(trafo["q_to_mvar"], -18. + shunt, places=6)
        labels = {a.name: a.text for a in metered(ws, layers).layout.annotations}
        self.assertEqual(labels.keys(), readings.keys())
        self.assertIn("-60 MW / -18 Mvar", labels["load:330:L1"])
        self.assertIn(f"{shunt:+.4g} Mvar", labels["shunt:330:C1"])
        ws.execute("run_contingencies", outages=[trafo["branch_id"]])
        self.assertFalse(any(uid.startswith(("shunt:330:", "load:330:")) for uid in ws.report["device_bus_injections"]))
        ws.set_service("load:330:L1", False)
        self.assertFalse(metered(ws, layers).layout.annotations)
        ws.execute("run_ac")
        self.assertNotIn("load:330:L1", ws.report["device_bus_injections"])

    def test_visible_controls_and_preferences_survive_tab_change(self):
        app = open_workspace(60, "raw3")
        widget(app.button, "Run AC power flow").click().run()
        widget(app.toggle, "Mvar").set_value(True).run()
        widget(app.toggle, "Thermal %").set_value(False).run()
        widget(app.selectbox, "Flow terminal").select("To bus").run()
        go_to(app, "Equipment")
        go_to(app, "One-line & atlas")
        self.assertTrue(widget(app.toggle, "Mvar").value)
        self.assertFalse(widget(app.toggle, "Thermal %").value)
        self.assertEqual(widget(app.selectbox, "Flow terminal").value, "To bus")
        spec = drawing_spec(app)
        self.assertTrue(spec["layout"]["annotations"])
        self.assertTrue(all("Mvar" in a["text"] and "% load" not in a["text"] for a in spec["layout"]["annotations"]))
        self.assertFalse(app.error)
        self.assertFalse(app.exception)
