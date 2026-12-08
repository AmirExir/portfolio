"""Numerical agreement between the batched timeline, explicit project schedules and AC verification."""
from copy import deepcopy
from dataclasses import replace
import unittest

from GNN.activs_geography import DEMO_CASE
from GNN.activs_model import load_model
from GNN.aeg_case import load_demo
from GNN.aeg_interconnection import demand_for_project, run_interconnection
from GNN.aeg_interconnection_options import project_crosscheck
from GNN.aeg_interconnection_timeline import screen_voltage_timeline
from GNN.aeg_workspace import Workspace
from GNN.gnn_device import checked_device
from GNN.predict_activs import voltage_scores


class TexasProjectVoltageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ws = Workspace(load_demo("activsg2000"))

    def test_timeline_with_repeat_and_partial_batch_matches_explicit_single_graphs(self) -> None:
        ws = self.ws
        # 17 unique inputs exercise both a full batch and a one-graph remainder.
        profile = [dict(hour=i + 1, background_factor=1.0 - .001 * i,
                        project_fraction=i / 16) for i in range(17)]
        profile.append(dict(profile[0], hour=18))
        outage = "branch:1"
        args = dict(bus_id=1001, peak_mw=25., power_factor=.98, profile=profile, outages=[outage])
        result = screen_voltage_timeline(ws, **args, device="cpu")
        self.assertEqual(result["metadata"]["runtime"]["device"], "cpu")
        self.assertEqual((result["summary"]["model_graphs"], len(result["rows"])), (34, 36))
        self.assertFalse(ws.edits)
        model, contract = load_model(DEMO_CASE.with_name("activsg2000-prior-voltage.gmodel"))
        backend = checked_device("cpu")
        base = ws.case.net
        for i in (1, 16, 17):
            row = profile[i]
            for state_index, state in enumerate((None, outage)):
                with self.subTest(hour=row["hour"], outage=state):
                    observed = result["rows"][2 * i + state_index]
                    net = deepcopy(base)
                    demand = demand_for_project(1001, 25. * row["project_fraction"], .98, row["background_factor"])
                    demand.apply(net, {r.equipment_id: r for r in ws.case.equipment.itertuples()})
                    if state:
                        net.line.at[ws._item(state).pp_index, "in_service"] = False
                    scale = (net.load.p_mw * net.load.scaling).sum() / (base.load.p_mw * base.load.scaling).sum()
                    scores, _, kv = voltage_scores(model, base, net, scale, bool(state), backend)
                    scored = scores[kv > 100.]
                    self.assertEqual(observed["alert_buses"], int((scored >= contract["validation_cutoff"]).sum()))
                    self.assertEqual(result["alert_bus_sets"][observed["alert_set"]],
                                     net.bus.index[kv > 100.][scored >= contract["validation_cutoff"]].tolist())
                    self.assertAlmostEqual(observed["highest_score"], float(scored.max()), places=5)
                    self.assertEqual(observed["highest_score_bus_id"], net.bus.index[kv > 100.][scored.argmax()])

    def test_selected_outage_verification_and_criteria_guards(self) -> None:
        ws = Workspace(self.ws.case)
        args = dict(bus_id=1001, peak_mw=25., power_factor=.98,
                    profile=[dict(hour=1, background_factor=1., project_fraction=1.)], outages=["branch:1"])
        report = run_interconnection(ws, **args)
        check = project_crosscheck(ws, report, 1, "cpu", outage="branch:1")
        self.assertEqual(check["runtime"]["hardware"], "CPU")
        self.assertEqual(check["targets"]["voltage"]["assessed"], 1551)
        self.assertEqual(check["targets"]["voltage"]["missed"], len(check["missed_bus_ids"]))
        with self.assertRaisesRegex(ValueError, "included"):
            project_crosscheck(ws, report, 1, "cpu", outage="branch:3")
        with self.assertRaisesRegex(ValueError, "distinct"):
            screen_voltage_timeline(ws, **dict(args, outages=["branch:1", "branch:1"]), device="cpu")
        ws.set_limits(replace(ws.limits, low_pu=.93))
        with self.assertRaisesRegex(ValueError, "voltage band"):
            screen_voltage_timeline(ws, **args, device="cpu")
