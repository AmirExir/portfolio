"""Independent single-outage screening, compact outputs and electrical-state validity."""
from __future__ import annotations

import csv
import io
import json
import unittest
from unittest.mock import patch

import pandapower as pp

from GNN.aeg_case import load_demo
from GNN.aeg_studies import StudyLimits, solve_case
from GNN.aeg_sweep import run_sweep, sweep_csv
from GNN.tests.test_aeg_studies import radial_case


class SweepTests(unittest.TestCase):
    def test_whole_ieee_rts24_and_downloadable_provenance(self) -> None:
        case = load_demo("ieee24")
        updates = []
        results = run_sweep(case, progress=lambda i, n, uid: updates.append((i, n, uid)))
        self.assertEqual((results["attempted"], len(results["outages"])), (38, 38))
        ids = case.branches.branch_id.tolist()
        self.assertEqual([row["outage"] for row in results["outages"]], ids)
        self.assertEqual(updates, [(i, 38, uid) for i, uid in enumerate(ids, start=1)])
        self.assertEqual(results["base"]["monitored_branches"], 38)
        selected = next(r for r in results["outages"] if r["outage"] == "line:2")
        detail = solve_case(case, outage="line:2")
        self.assertEqual(selected["status"], detail["status"])
        for key in ("high_buses", "low_buses", "overloaded_branches", "monitored_branches"):
            self.assertEqual(selected[key], detail["summary"][key])
        self.assertEqual(selected["monitored_branches"], 37)
        peak = max((r for r in detail["branches"] if r["loading_percent"] is not None),
                   key=lambda r: r["loading_percent"])
        self.assertEqual(selected["max_loading_circuit"], peak["equipment_id"])
        self.assertEqual(selected["max_loading_percent"], peak["loading_percent"])
        json.dumps(results, allow_nan=False)
        data = list(csv.DictReader(io.StringIO(sweep_csv(results).decode())))
        self.assertTrue(all(r["source_sha256"] == case.source_sha256 for r in data))
        self.assertTrue(all(json.loads(r["study_limits"]) == results["limits"] for r in data))
        self.assertEqual(len(data), 38)

    def test_one_unsolvable_outage_and_supply_loss_are_both_reported(self) -> None:
        case = radial_case()
        actual = pp.runpp
        def selective_failure(net, **kwargs):
            if not net.line.at[9, "in_service"]:
                raise pp.LoadflowNotConverged("fixture numerical failure")
            return actual(net, **kwargs)
        # The first opened branch strands two buses. The other circuit produces an
        # explicit solver failure for its remaining energized section.
        with patch("GNN.aeg_studies.pp.runpp", side_effect=selective_failure):
            results = run_sweep(case)
        self.assertEqual(results["status_counts"], {"partial supply": 1, "failed": 1})
        island, failure = results["outages"]
        self.assertEqual(island["unsupplied_buses"], 2)
        self.assertEqual(island["unsupplied_scheduled_load_mw"], 9.)
        self.assertIsNone(island["overloaded_branches"])
        self.assertIsNone(failure["low_buses"])
        self.assertIsNone(failure["min_vm_pu"])
        self.assertTrue(any("fixture numerical failure" in x for x in failure["diagnostics"]))
        self.assertTrue(case.net.line.in_service.all())

    def test_edited_service_and_missing_emergency_limits(self) -> None:
        case = radial_case()
        edits = {"branch:7": False}
        report = run_sweep(case, edits, limits=StudyLimits(post_rating="emergency"))
        self.assertEqual(report["edits"], edits)
        self.assertEqual([r["outage"] for r in report["outages"]], ["branch:9"])
        self.assertEqual(report["outages"][0]["base_connection"], "Unsupplied")
        self.assertTrue(case.net.line.in_service.all())
        with self.assertRaisesRegex(ValueError, "no in-service"):
            run_sweep(case, {"branch:7": False, "branch:9": False})

    def test_large_model_limit_before_any_solve(self) -> None:
        case = radial_case()
        case.branches = case.branches.iloc[[0]*101]
        with patch("GNN.aeg_sweep.solve_case") as solver, self.assertRaisesRegex(ValueError, "100 circuits"):
            run_sweep(case)
        solver.assert_not_called()


class SweepGuiTests(unittest.TestCase):
    def test_real_study_results_sweep_and_detail(self) -> None:
        from GNN.tests.test_aeg_workbench import open_workspace, widget

        app = open_workspace(60)
        widget(app.selectbox, "Network model").select("ieee24").run()
        widget(app.button, "Open library case").click().run()
        app.radio(key="aeg_section").set_value("Study results").run()
        widget(app.button, "Run all circuit outages").click().run()
        saved = app.session_state.aeg_workspace.sweep_report
        self.assertEqual(saved["attempted"], 38)
        self.assertEqual(saved["status_counts"], {"partial supply": 1, "failed": 1, "converged": 36})
        downloads = {button.proto.label for button in app.get("download_button")}
        self.assertIn("Download sweep CSV", downloads)
        self.assertIn("Download sweep JSON", downloads)
        widget(app.selectbox, "Sweep outage to inspect").select("line:9").run()
        widget(app.button, "Open full outage result").click().run()
        report = app.session_state.aeg_workspace.report
        self.assertEqual(report["outage"], "line:9")
        self.assertEqual(report["status"], "partial supply")
        app.radio(key="aeg_section").set_value("Equipment").run()
        widget(app.selectbox, "Equipment table").select("Branches").run()
        widget(app.button, "Take out of service").click().run()
        app.radio(key="aeg_section").set_value("Study results").run()
        self.assertIsNone(app.session_state.aeg_workspace.sweep_report)
        app.radio(key="aeg_section").set_value("Study assistant").run()
        app.chat_input[0].set_value("run all circuit outages").run()
        app.radio(key="aeg_section").set_value("Study results").run()
        self.assertEqual(app.session_state.aeg_workspace.sweep_report["attempted"], 37)
        self.assertIn("Download sweep JSON", [b.proto.label for b in app.get("download_button")])
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
