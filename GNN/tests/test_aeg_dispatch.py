"""Independent dispatch balances, original-unit mapping and AC eligibility regressions."""
from __future__ import annotations

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandapower as pp

from GNN.aeg_case import load_demo
from GNN.aeg_dispatch import TexasDispatch, plan_dispatch
from GNN.aeg_dispatch_comparison import compare_dispatch_audits
from GNN.aeg_interconnection import demand_for_project, run_interconnection, solve_interconnection_snapshot
from GNN.aeg_interconnection_audit import audit_voltage_timeline
from GNN.aeg_interconnection_options import project_crosscheck, run_uprate
from GNN.aeg_interconnection_texas import reference_voltage_flags
from GNN.aeg_interconnection_timeline import screen_voltage_timeline
from GNN.aeg_workspace import Workspace


class HeadroomAllocationTests(unittest.TestCase):
    def setUp(self) -> None:
        # 110 MW generated for 100 MW of load. Co-located units have 10:30 MW upward
        # range and 20:30 MW downward range. A third machine is offline.
        net = self.net = pp.create_empty_network()
        pp.create_bus(net, 138., index=17)
        pp.create_bus(net, 138., index=88)
        pp.create_load(net, 17, p_mw=100.)
        pp.create_gen(net, 17, p_mw=40., index=7)
        pp.create_gen(net, 88, p_mw=77., index=3, in_service=False)
        pp.create_sgen(net, 17, p_mw=50., index=5)
        pp.create_ext_grid(net, 88, index=8)
        units = dict(base_p=np.array([40., 20., 50.]), low=np.array([20., 0., 20.]),
                     high=np.array([50., 100., 80.]),
                     members={kind: (np.array([position]), np.array([index])) for position, (kind, index)
                              in enumerate((("gen", 7), ("ext_grid", 8), ("sgen", 5)))})
        self.plan = TexasDispatch(net, units)

    def test_directional_weights_fixed_reference_and_colocated_generators(self) -> None:
        for background, project, expected in [(1., 20., [45.5, 20., 66.5]), (.9, 0., [35.6, 20., 43.4]),
                                               (1., 0., [40., 20., 50.]), (1., 40. / 1.1, [50., 20., 80.])]:
            with self.subTest(background=background, project=project):
                schedule = self.plan.schedule(background, project)
                np.testing.assert_allclose(schedule, expected, rtol=0, atol=1e-10)
                np.testing.assert_allclose(self.plan.bus_mw(schedule), [expected[0] + expected[2], 0.])
                copy = deepcopy(self.net)
                self.plan.apply(copy, schedule)
                self.assertAlmostEqual(copy.gen.at[7, "p_mw"], expected[0])
                self.assertAlmostEqual(copy.sgen.at[5, "p_mw"], expected[2])
                self.assertEqual(copy.gen.at[3, "p_mw"], 77.)
                self.assertFalse(copy.gen.at[3, "in_service"])
                self.assertEqual(self.net.gen.at[7, "p_mw"], 40.)

    def test_no_silent_clipping_or_fallback(self) -> None:
        for background, demand in [(1., 37.), (.5, 0.), (1., -1.), (np.nan, 0.), (True, 0.)]:
            with self.subTest(background=background, demand=demand), self.assertRaises(ValueError):
                self.plan.schedule(background, demand)
        with self.assertRaises(ValueError):
            self.plan.apply(self.net, np.array([61., 20., 50.]))
        for option in ("headroom", "unexpected"):
            with self.assertRaises(ValueError):
                plan_dispatch(load_demo("raw3"), {}, {}, option)


class TexasDispatchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ws = Workspace(load_demo("activsg2000"))
        cls.inputs = dict(bus_id=2132, peak_mw=24., power_factor=.95, outages=["branch:1"],
                          profile=[dict(hour=1, background_factor=1.015, project_fraction=1.)])
        cls.screen = screen_voltage_timeline(cls.ws, **cls.inputs, device="cpu", dispatch="headroom")

    def test_same_scheduled_mw_in_batched_model_explicit_features_and_ac(self) -> None:
        from GNN.activs_geography import DEMO_CASE
        from GNN.activs_model import load_model
        from GNN.gnn_device import checked_device
        from GNN.predict_activs import voltage_scores

        base = self.ws.case.net
        model, contract = load_model(DEMO_CASE.with_name("activsg2000-prior-voltage.gmodel"))
        proposal = deepcopy(base)
        demand = demand_for_project(2132, 24., .95, 1.015)
        demand.apply(proposal, {row.equipment_id: row for row in self.ws.case.equipment.itertuples()})
        # Calculate the change independently from the pinned source totals and upward MW ranges.
        delta = 68724.74 * (.015 + 24. / 67109.21)
        tables = (proposal.gen, proposal.sgen)
        total = sum((t.max_p_mw - t.p_mw)[t.in_service].sum() for t in tables)
        for table in tables:
            table.loc[table.in_service, "p_mw"] += (table.max_p_mw - table.p_mw)[table.in_service] * delta / total
        for row in self.screen["rows"]:
            if row["outage"]:
                proposal.line.at[self.ws._item(row["outage"]).pp_index, "in_service"] = False
            scores, _, kv = voltage_scores(model, base, proposal, 1.015 + 24. / 67109.21,
                                            bool(row["outage"]), checked_device("cpu"))
            expected = base.bus.index[(kv > 100.) & (scores >= contract["validation_cutoff"])]
            self.assertEqual(self.screen["alert_bus_sets"][row["alert_set"]], expected.tolist())
            self.assertAlmostEqual(row["highest_score"], float(scores[kv > 100.].max()), places=5)
        self.assertEqual(len({r["schedule_sha256"] for r in self.screen["rows"]}), 1)
        ac = solve_interconnection_snapshot(self.ws, bus_id=2132, requested_mw=24., power_factor=.95,
                                           background_factor=1.015, dispatch="headroom")
        self.assertEqual(ac["source_limit_violations"], [])
        for table in tables:
            for unit in table.itertuples():
                if unit.in_service:
                    self.assertAlmostEqual(ac["generator_injections"][unit.source_key]["p_mw"], unit.p_mw)
                else:
                    self.assertNotIn(unit.source_key, ac["generator_injections"])
        self.assertEqual(ac["dispatch_summary"]["schedule_sha256"], self.screen["rows"][0]["schedule_sha256"])
        self.assertAlmostEqual(ac["dispatch_summary"]["change_mw"], delta)
        self.assertFalse(self.ws.parameters or self.ws.edits or self.ws.reports)
        readings = ac["generator_injections"]
        first = next(iter(readings))
        readings[first]["q_mvar"] = None
        with self.assertRaisesRegex(ValueError, "readings"):
            reference_voltage_flags(ac, base.bus.vn_kv, 0.)

    def test_fixed_rejections_and_rescheduled_acceptance_are_distinct(self) -> None:
        fixed = screen_voltage_timeline(self.ws, **self.inputs, device="cpu")
        rejected = audit_voltage_timeline(self.ws, fixed, sample_hours=1, seed=2026)
        self.assertEqual(rejected["summary"]["accepted_states"], 0)
        self.assertEqual(rejected["summary"]["fully_accepted_hours"], 0)
        for row in rejected["rows"]:
            self.assertEqual(row["ac_status"], "converged")
            self.assertIn("generator:379", row["reason"])
            self.assertIn("MW", row["reason"])
        accepted = audit_voltage_timeline(self.ws, self.screen, sample_hours=1, seed=2026)
        self.assertEqual(accepted["summary"]["fully_accepted_hours"], 1)
        self.assertEqual(accepted["summary"]["assessed_bus_states"], 2 * 1551)
        self.assertEqual(accepted["metadata"]["dispatch"], "headroom")
        json.dumps(accepted, allow_nan=False)
        comparison = compare_dispatch_audits(rejected, accepted)
        self.assertEqual(comparison["matched_count"], 0)
        self.assertIsNone(comparison["scenarios"]["headroom"]["matched_states"]["violation_f1"])

    def test_paired_comparison_recomputes_counts_and_declines_mismatched_exports(self) -> None:
        inputs = dict(self.inputs, profile=[*self.inputs["profile"],
                                          dict(hour=2, background_factor=1., project_fraction=1.)])
        def verify(mode: str) -> dict:
            screen = screen_voltage_timeline(self.ws, **inputs, device="cpu", dispatch=mode)
            return audit_voltage_timeline(self.ws, screen, sample_hours=2, seed=2026)

        fixed, shared = verify("fixed"), verify("headroom")
        shared["rows"].reverse()
        comparison = compare_dispatch_audits(fixed, shared)
        self.assertEqual(comparison["matched_states"], [dict(hour=2, outage=None), dict(hour=2, outage="branch:1")])
        scores = comparison["scenarios"]
        self.assertEqual(scores["fixed"]["all_states"]["accepted_states"], 2)
        self.assertEqual(scores["headroom"]["all_states"]["accepted_states"], 4)
        for name, report in (("fixed", fixed), ("headroom", shared)):
            expected = [r for r in report["rows"] if r["hour"] == 2]
            for key in ("detected", "missed", "false_alerts", "in_range"):
                self.assertEqual(scores[name]["matched_states"][key], sum(r[key] for r in expected))
        json.dumps(comparison, allow_nan=False)
        for bad in (dict(shared, rows=shared["rows"][:-1]), dict(shared, rows=shared["rows"] * 2),
                    dict(shared, metadata=dict(shared["metadata"], bus_id=1001)), {},
                    dict(shared, rows=[dict(shared["rows"][0], requested_mw=0.), *shared["rows"][1:]]),
                    dict(shared, rows=[dict(shared["rows"][0], detected=-1), *shared["rows"][1:]])):
            with self.assertRaises(ValueError):
                compare_dispatch_audits(fixed, bad)

    def test_stale_screen_or_edited_case_rejected_before_ac(self) -> None:
        with patch("GNN.aeg_interconnection_audit.solve_interconnection_snapshot") as solve:
            for mode, digest in (("fixed", self.screen["rows"][0]["schedule_sha256"]),
                                 ("headroom", None), ("headroom", "0" * 64)):
                changed = deepcopy(self.screen)
                changed["metadata"]["dispatch"] = mode
                changed["rows"][0]["schedule_sha256"] = digest
                with self.assertRaisesRegex(ValueError, "schedule"):
                    audit_voltage_timeline(self.ws, changed, sample_hours=1, seed=0)
            solve.assert_not_called()
        edited = Workspace(self.ws.case)
        edited.set_service("branch:1", False)
        with self.assertRaisesRegex(ValueError, "original"):
            solve_interconnection_snapshot(edited, bus_id=2132, requested_mw=24., power_factor=.95,
                                           background_factor=1., dispatch="headroom")

    def test_infeasible_last_hour_is_identified_before_any_ac_study(self) -> None:
        with patch("GNN.aeg_interconnection.solve_case") as solve:
            for factor, direction in ((.1, "downward"), (2., "upward")):
                profile = [*self.inputs["profile"], dict(hour=2, background_factor=factor, project_fraction=1.)]
                with self.assertRaisesRegex(ValueError, f"Hour 2 .*{direction}.*MW"):
                    run_interconnection(self.ws, **dict(self.inputs, profile=profile), dispatch="headroom")
            solve.assert_not_called()

    def test_uprate_and_pointwise_crosscheck_preserve_study_dispatch(self) -> None:
        study = run_interconnection(self.ws, **self.inputs, dispatch="headroom")
        revised = run_uprate(self.ws, study, "branch:291", 10.)
        self.assertEqual(revised["metadata"]["dispatch"], "headroom")
        self.assertEqual(revised["rows"][0]["project_dispatch"], study["rows"][0]["project_dispatch"])
        self.assertNotEqual(study["rows"][0]["baseline_dispatch"], study["rows"][0]["project_dispatch"])
        check = project_crosscheck(self.ws, study, 1, "cpu", outage="branch:1")
        self.assertEqual(check["dispatch_summary"], study["rows"][1]["project_dispatch"])
        self.assertEqual(check["targets"]["voltage"]["assessed"], 1551)
