"""AC reference, coverage, independence and discrete relief tests for interconnection studies."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandapower as pp

from GNN.aeg_case import load_demo
from GNN.aeg_interconnection import _summarize, run_interconnection, solve_interconnection_snapshot
from GNN.aeg_studies import DemandOverlay, StudyLimits, solve_case
from GNN.aeg_workspace import Workspace


LINE = "line:101:205:A"
TRAFO = "transformer:205:330:T1"
PROFILE = [dict(hour=1, background_factor=1., project_fraction=1.)]


class InterconnectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case = load_demo("raw3")

    def setUp(self) -> None:
        self.ws = Workspace(self.case)
        self.args = dict(bus_id=330, peak_mw=30., power_factor=.95, profile=PROFILE, outages=[LINE])

    def test_confirmed_relief_and_preexisting_outage_reference(self) -> None:
        report = run_interconnection(self.ws, **self.args)
        base, post = report["rows"]
        self.assertEqual([r["assessment"] for r in (base, post)], ["Constrained", "Constrained"])
        self.assertEqual(post["baseline_assessment"], "Clear")
        self.assertEqual((base["peak_branch_id"], post["peak_branch_id"]), (TRAFO, "line:101:205:B"))
        self.assertAlmostEqual(post["peak_loading_percent"], 132.57544, places=4)
        self.assertEqual((post["new_violation_count"], post["worsened_violation_count"]), (2, 0))
        self.assertEqual({c["equipment_id"] for c in post["constraints"]}, {TRAFO, "line:101:205:B"})
        self.assertEqual(report["schedule"][0]["curtailment_mw"], 22.5)
        for outage in (None, LINE):
            independent = solve_interconnection_snapshot(self.ws, bus_id=330, requested_mw=7.5,
                power_factor=.95, background_factor=1., outage=outage)
            self.assertTrue(all(row["thermal_status"] != "Overloaded" for row in independent["branches"]))
        self.assertFalse(self.case.net.converged)
        self.assertEqual(len(self.case.net.load), 1)
        self.assertEqual(self.ws.reports, {})
        json.dumps(report, allow_nan=False)

    def test_existing_load_scaling_after_edits_project_at_empty_bus_and_pf(self) -> None:
        original = self.case.equipment.loc[self.case.equipment.pp_table.eq("load"), "equipment_id"].item()
        self.ws.set_parameters(original, {"p_mw": 80., "q_mvar": 20.})
        overlay = DemandOverlay(205, .5, 16., 12.)
        actual = solve_case(self.case, self.ws.edits, parameters=self.ws.parameters,
                            demand=overlay, include_device_readings=True)
        self.assertEqual(actual["device_bus_injections"][original], dict(p_mw=-40., q_mvar=-10.))
        self.assertEqual(actual["device_bus_injections"]["interconnection:project"], dict(p_mw=-16., q_mvar=-12.))
        snapshot = solve_interconnection_snapshot(self.ws, bus_id=205, requested_mw=16., power_factor=.8,
                                                 background_factor=.5)
        expected = deepcopy(self.case.net)
        expected.load.loc[:, ["p_mw", "q_mvar"]] = [40., 10.]
        pp_bus = int(self.case.buses.loc[self.case.buses.bus_id.eq(205), "pp_index"].item())
        pp.create_load(expected, bus=pp_bus, p_mw=16., q_mvar=12.)
        pp.runpp(expected, **snapshot["solver"]["options"])
        np.testing.assert_allclose([r["vm_pu"] for r in snapshot["buses"]], expected.res_bus.vm_pu, atol=1e-10)
        self.assertEqual(self.case.net.load.p_mw.iloc[0], 60.)

    def test_missing_rating_and_disconnected_supply_never_certify_relief(self) -> None:
        branches = self.case.branches.copy()
        branches.loc[branches.branch_id.eq(TRAFO), "rating_mva"] = np.nan
        ws = Workspace(replace(self.case, branches=branches))
        report = run_interconnection(ws, **{**self.args, "outages": [TRAFO]})
        intact, post = report["rows"]
        self.assertEqual(intact["assessment"], "Indeterminate")
        self.assertEqual(intact["unassessed_energized_branches"], 1)
        self.assertEqual(post["project_status"], "partial supply")
        self.assertAlmostEqual(post["unsupplied_load_mw"], 90.)
        self.assertIsNone(post["new_violation_count"])
        self.assertIsNone(report["schedule"][0]["verified_served_mw"])

    def test_preexisting_constraint_is_not_resolved_by_zeroing_project(self) -> None:
        self.ws.set_limits(StudyLimits(thermal_percent=65.))
        report = run_interconnection(self.ws, **{**self.args, "outages": []})
        row = report["rows"][0]
        self.assertEqual(row["baseline_assessment"], "Constrained")
        self.assertEqual(row["worsened_violation_count"], 1)
        transformer = next(c for c in row["constraints"] if c["equipment_id"] == TRAFO)
        self.assertEqual(transformer["change"], "Worsened")
        self.assertIsNone(row["verified_served_mw"])
        self.assertIsNone(report["schedule"][0]["curtailment_mw"])

    def test_unrated_open_or_offline_circuit_does_not_block_remaining_coverage(self) -> None:
        branches = self.case.branches.copy()
        branches.loc[branches.branch_id.eq(LINE), "rating_mva"] = np.nan
        ws = Workspace(replace(self.case, branches=branches))
        ws.set_service(LINE, False)
        report = run_interconnection(ws, **{**self.args, "outages": [], "peak_mw": 1.})
        self.assertEqual(report["rows"][0]["assessment"], "Clear")
        self.assertEqual(report["metadata"]["edits"], {LINE: False})

    def test_single_ended_charging_terminal_requires_a_rating(self) -> None:
        branches = self.case.branches.copy()
        branches.loc[branches.branch_id.eq(LINE), "rating_mva"] = np.nan
        net = deepcopy(self.case.net)
        index = int(branches.loc[branches.branch_id.eq(LINE), "pp_index"].item())
        pp.create_switch(net, int(net.line.at[index, "from_bus"]), element=index, et="l", closed=False)
        ws = Workspace(replace(self.case, branches=branches, net=net))
        kw = dict(bus_id=330, requested_mw=1., power_factor=.95, background_factor=1.)
        report = solve_interconnection_snapshot(ws, **kw)
        branch = next(r for r in report["branches"] if r["branch_id"] == LINE)
        self.assertEqual(branch["connected_terminals"], 1)
        self.assertEqual(_summarize(report).assessment, "Indeterminate")
        pp.create_switch(net, int(net.line.at[index, "to_bus"]), element=index, et="l", closed=False)
        report = solve_interconnection_snapshot(ws, **kw)
        branch = next(r for r in report["branches"] if r["branch_id"] == LINE)
        self.assertEqual(branch["connected_terminals"], 0)
        self.assertEqual(_summarize(report).assessment, "Clear")
        study = run_interconnection(ws, **{**self.args, "outages": [LINE], "peak_mw": 1.})
        self.assertEqual(study["metadata"]["outage_connections"][LINE]["connected_terminals"], 0)
        self.assertIn("0 energized terminal(s)", study["rows"][1]["diagnostics"][-1])

    def test_solved_with_missing_monitored_voltage_or_source_reading_stays_indeterminate(self) -> None:
        result = solve_interconnection_snapshot(self.ws, bus_id=330, requested_mw=1.,
                                                power_factor=1., background_factor=1.)
        missing = deepcopy(result)
        missing["buses"][0].update(vm_pu=None, voltage_status="Unavailable")
        covered = _summarize(missing)
        self.assertEqual((covered.assessment, covered.missing_voltage), ("Indeterminate", 1))
        next(iter(result["generator_injections"].values()))["p_mw"] = None
        self.assertEqual(_summarize(result).assessment, "Indeterminate")

    def test_failed_solve_is_reported_and_has_no_verified_schedule(self) -> None:
        with patch("GNN.aeg_studies.pp.runpp", side_effect=pp.LoadflowNotConverged("injected failure")):
            result = run_interconnection(self.ws, **{**self.args, "outages": []})
        row = result["rows"][0]
        self.assertEqual(row["project_status"], "failed")
        self.assertEqual(row["assessment"], "Indeterminate")
        self.assertTrue(any("injected failure" in s for s in row["diagnostics"]))
        self.assertIsNone(row["peak_loading_percent"])
        self.assertIsNone(result["schedule"][0]["verified_served_mw"])

    def test_declared_source_bound_and_working_load_enter_mitigation_decision(self) -> None:
        source = self.case.equipment.loc[self.case.equipment.pp_table.eq("ext_grid"), "equipment_id"].item()
        self.ws.set_parameters(source, {"max_p_mw": 43.})
        result = run_interconnection(self.ws, **{**self.args, "peak_mw": 9., "outages": []})
        row = result["rows"][0]
        bound = next(c for c in row["constraints"] if c["equipment_id"] == source)
        self.assertEqual((bound["kind"], bound["change"], bound["unit"]), ("max_p_mw", "New", "MW"))
        self.assertLess(bound["baseline_value"], 43.)
        self.assertGreater(bound["project_value"], 43.)
        self.assertGreater(result["schedule"][0]["curtailment_mw"], 0.)

    def test_common_fraction_must_be_reverified_on_each_topology(self) -> None:
        # A feasible high-load point on the intact system need not imply feasible lower points.
        reference = solve_interconnection_snapshot(self.ws, bus_id=330, requested_mw=0., power_factor=1.,
                                                  background_factor=1.)
        seen = set()
        def synthetic(ws: Workspace, *, outage: str | None, requested_mw: float, **kwargs: object) -> dict:
            seen.add((outage, requested_mw))
            response = deepcopy(reference)
            response["outage"] = outage
            row = response["branches"][-1]
            feasible = requested_mw in ((30., 0.) if outage is None else (15., 0.))
            row.update(thermal_status="In range" if feasible else "Overloaded",
                       loading_percent=90. if feasible else 110.)
            return response
        with patch("GNN.aeg_interconnection.solve_interconnection_snapshot", side_effect=synthetic):
            report = run_interconnection(self.ws, **self.args)
        self.assertEqual([r["verified_served_mw"] for r in report["rows"]], [30., 15.])
        self.assertEqual(report["schedule"][0]["verified_served_mw"], 0.)
        self.assertIn((None, 15.), seen)
        self.assertIn((None, 7.5), seen)

    def test_all_repeated_annual_hours_reuse_identical_ac_state(self) -> None:
        profile = [dict(hour=i + 1, background_factor=1., project_fraction=0.) for i in range(8760)]
        result = run_interconnection(self.ws, **{**self.args, "profile": profile, "outages": []})
        self.assertEqual(result["summary"]["ac_solves"], 1)
        self.assertEqual(result["summary"]["clear_states"], 8760)
        self.assertEqual(result["schedule"][-1], dict(hour=8760, requested_mw=0., verified_served_mw=0.,
                                                    curtailment_mw=0., status="Verified"))

    def test_edit_during_run_cannot_change_later_hours(self) -> None:
        def change_live_session(done: int, total: int, label: str) -> None:
            self.ws.set_service("bus:330", False)
            self.ws.set_limits(StudyLimits(thermal_percent=10.))

        profile = [*PROFILE, dict(hour=2, background_factor=.95, project_fraction=1.)]
        result = run_interconnection(self.ws, **{**self.args, "profile": profile, "peak_mw": 1.,
                                                "outages": []}, progress=change_live_session)
        self.assertEqual(result["summary"]["clear_states"], 2)
        self.assertEqual(result["metadata"]["edits"], {})
        self.assertEqual(result["metadata"]["limits"]["thermal_percent"], 100.)
        self.assertFalse(self.ws.active("bus:330"))

    def test_validation_precedes_first_solve(self) -> None:
        for overrides in (dict(bus_id=True), dict(bus_id=1000), dict(peak_mw=-1.), dict(peak_mw=np.inf),
                          dict(power_factor=np.nan), dict(outages=[LINE, LINE]), dict(outages="bad"),
                          dict(outages=["bus:101"]), dict(profile=[dict(hour=2, background_factor=1.,
                                                                             project_fraction=1.)])):
            with self.subTest(overrides=overrides), patch("GNN.aeg_interconnection.solve_case") as solver:
                with self.assertRaises(ValueError):
                    run_interconnection(self.ws, **{**self.args, **overrides})
                solver.assert_not_called()
        self.ws.set_service("bus:330", False)
        with self.assertRaisesRegex(ValueError, "in service"):
            run_interconnection(self.ws, **self.args)
