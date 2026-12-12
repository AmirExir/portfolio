"""Deterministic circuit and state-isolation checks for the AEGLab study runner."""
from __future__ import annotations

import json
from math import sqrt
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pandapower as pp

from GNN.aeg_studies import StudyLimits, contingency_batch_limit, run_contingencies, solve_case
from GNN.aeg_case import load_demo


def radial_case() -> SimpleNamespace:
    """Return a small rated feeder with external source numbering and a reversed source branch."""
    net = pp.create_empty_network(sn_mva=10, f_hz=60)
    buses, branches, equipment = [], [], []
    for i, bus_id in ((12, 401), (18, 402), (29, 403)):
        pp.create_bus(net, vn_kv=20., index=i)
        uid = f"bus:{bus_id}"
        equipment.append(dict(equipment_id=uid, pp_table="bus", pp_index=i, in_service=True))
        buses.append(dict(equipment_id=uid, pp_index=i, bus_id=bus_id, nominal_kv=20., name=uid))
    pp.create_ext_grid(net, bus=12, index=4, max_p_mw=8.)
    pp.create_load(net, bus=29, p_mw=9., q_mvar=2., index=8)
    for i, first, second, start, end in ((7, 12, 18, 402, 401), (9, 18, 29, 402, 403)):
        pp.create_line_from_parameters(net, first, second, length_km=1., r_ohm_per_km=.1,
                                       x_ohm_per_km=.1, c_nf_per_km=0., max_i_ka=.2, index=i)
        uid = f"branch:{i}"
        equipment.append(dict(equipment_id=uid, pp_table="line", pp_index=i, in_service=True))
        branches.append(dict(branch_id=uid, kind="line", pp_table="line", pp_index=i,
                             from_bus=start, to_bus=end, rating_basis="current",
                             rating_mva=sqrt(3) * 20 * .2, emergency_rating_mva=12. if i == 7 else np.nan))
    pp.create_switch(net, bus=18, element=9, et="l", index=10)
    for table, i in (("ext_grid", 4), ("load", 8), ("switch", 10)):
        equipment.append(dict(equipment_id=f"{table}:{i}", pp_table=table, pp_index=i, in_service=True))
    return SimpleNamespace(case_id="radial-test", name="Radial test", source_sha256="fixture",
                           notes=(), net=net, buses=pd.DataFrame(buses), branches=pd.DataFrame(branches),
                           equipment=pd.DataFrame(equipment))


class StudyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = radial_case()

    def test_solved_powers_rating_orientation_and_source_limit(self) -> None:
        report = solve_case(self.case)
        self.assertEqual(report["status"], "converged", report["diagnostics"])
        self.assertEqual(report["summary"]["overloaded_branches"], 2)
        self.assertEqual(report["source_limit_violations"][0]["bound"], "max_p_mw")
        self.assertEqual(report["reference_sources"][0]["bus_id"], 401)
        self.assertGreater(report["reference_sources"][0]["p_mw"], 9.)
        upstream, downstream = report["branches"]
        self.assertLess(upstream["p_from_mw"], -9.)
        self.assertGreater(upstream["p_to_mw"], 9.)
        self.assertAlmostEqual(downstream["p_to_mw"], -9., places=6)
        self.assertAlmostEqual(downstream["q_to_mvar"], -2., places=6)
        end_vm = report["buses"][2]["vm_pu"]
        expected_loading = 100 * sqrt(85.) / (sqrt(3) * 20 * end_vm * .2)
        self.assertAlmostEqual(downstream["loading_percent"], expected_loading, places=5)
        self.assertFalse(self.case.net.converged)
        json.dumps(report, allow_nan=False)

    def test_service_edits_and_independent_outages(self) -> None:
        limits = StudyLimits(low_pu=.9999, post_low_pu=.9998, post_rating="emergency")
        base = solve_case(self.case, limits=limits)
        reports = run_contingencies(self.case, {}, ["branch:9", "load:8", "switch:10"], limits=limits)
        self.assertEqual(base["summary"]["low_buses"], 2)
        self.assertEqual(reports[0]["status"], "partial supply")
        self.assertEqual(reports[0]["summary"]["unsupplied_scheduled_load_mw"], 9.)
        self.assertEqual(reports[0]["summary"]["unsupplied_scheduled_load_mvar"], 2.)
        self.assertEqual(reports[0]["buses"][2]["voltage_status"], "Unsupplied")
        self.assertIsNone(reports[0]["buses"][2]["vm_pu"])
        self.assertEqual(reports[0]["branches"][1]["thermal_status"], "Out of service")
        self.assertIsNone(reports[0]["branches"][1]["loading_percent"])
        self.assertEqual(reports[1]["status"], "converged")
        self.assertEqual(reports[1]["branches"][0]["rating_mva"], 12.)
        self.assertEqual(reports[1]["branches"][1]["thermal_status"], "Unrated")
        self.assertIsNone(reports[1]["branches"][1]["loading_percent"])
        self.assertEqual(reports[1]["summary"]["low_buses"], 0)
        self.assertEqual(reports[2]["branches"][1]["thermal_status"], "Open switch")
        self.assertEqual(reports[2]["summary"]["unsupplied_buses"], 1)
        self.assertTrue(self.case.net.line.in_service.all() and self.case.net.switch.closed.all())
        self.assertTrue(self.case.net.load.in_service.all())
        json.dumps(reports, allow_nan=False)

    def test_unavailable_generator_injections_are_distinct_from_solved_zero(self) -> None:
        pp.create_sgen(self.case.net, bus=29, p_mw=0., q_mvar=0., index=13)
        uid = "sgen:13"
        self.case.equipment.loc[len(self.case.equipment)] = dict(
            equipment_id=uid, pp_table="sgen", pp_index=13, in_service=True)
        base = solve_case(self.case, include_injections=True)
        self.assertEqual(base["generator_injections"][uid], {"p_mw": 0., "q_mvar": 0.})
        for outage in ("branch:9", "bus:403"):
            with self.subTest(outage=outage):
                result = solve_case(self.case, outage=outage, include_injections=True, include_device_readings=True)
                self.assertEqual(result["generator_injections"][uid], {"p_mw": None, "q_mvar": None})
                self.assertNotIn(uid, result["device_bus_injections"])
                self.assertIsNotNone(result["generator_injections"]["ext_grid:4"]["p_mw"])
        offline = solve_case(self.case, outage=uid, include_injections=True)
        self.assertNotIn(uid, offline["generator_injections"])

    def test_missing_rating_scope_and_voltage_bands(self) -> None:
        self.case.branches.loc[0, "rating_mva"] = np.nan
        base = solve_case(self.case, limits=StudyLimits(min_kv_exclusive=20.))
        self.assertEqual(base["branches"][0]["thermal_status"], "Unrated")
        self.assertIsNone(base["branches"][0]["loading_percent"])
        self.assertEqual(base["summary"]["monitored_buses"], 0)
        self.assertTrue(all(b["voltage_status"] == "Outside kV scope" for b in base["buses"]))
        limits = StudyLimits(low_pu=1.0, post_low_pu=.97)
        base = solve_case(self.case, limits=limits)
        # Trip an independent, unloaded zero-MW element; the operating point remains unchanged.
        pp.create_load(self.case.net, bus=18, p_mw=0., index=11)
        self.case.equipment.loc[len(self.case.equipment)] = dict(equipment_id="load:11", pp_table="load",
                                                                pp_index=11, in_service=True)
        result = solve_case(self.case, limits=limits, outage="load:11")
        self.assertEqual(base["summary"]["low_buses"], 2)
        self.assertEqual(result["summary"]["low_buses"], 0)
        self.assertAlmostEqual(base["buses"][2]["vm_pu"], result["buses"][2]["vm_pu"])

    def test_unsupplied_unsolved_and_excluded_have_no_stale_numbers(self) -> None:
        pp.runpp(self.case.net, numba=False)
        outage = solve_case(self.case, {"ext_grid:4": False})
        self.assertEqual(outage["status"], "unsupplied")
        self.assertEqual(outage["summary"]["unsupplied_buses"], 3)
        self.assertEqual(outage["branches"][0]["thermal_status"], "Unsupplied")
        self.assertIsNone(outage["reference_sources"][0]["p_mw"])
        self.assertTrue(all(b["vm_pu"] is None for b in outage["buses"]))
        excluded = solve_case(self.case, {"bus:403": False})
        self.assertEqual(excluded["buses"][2]["voltage_status"], "Out of service")
        self.assertIsNone(excluded["buses"][2]["vm_pu"])
        with patch("GNN.aeg_studies.pp.runpp", side_effect=pp.LoadflowNotConverged("fixture failure")):
            failed = solve_case(self.case)
        self.assertEqual(failed["status"], "failed")
        self.assertTrue(any("fixture failure" in w for w in failed["diagnostics"]))
        self.assertTrue(all(b["vm_pu"] is None for b in failed["buses"]))
        self.assertTrue(all(b["p_from_mw"] is None and b["loading_percent"] is None for b in failed["branches"]))

    def test_validate_before_any_solve(self) -> None:
        with self.assertRaises(ValueError):
            StudyLimits(post_low_pu=1.1)
        with self.assertRaises(ValueError):
            StudyLimits(thermal_percent=float("nan"))
        with self.assertRaisesRegex(ValueError, "at most"):
            run_contingencies(self.case, {}, ["branch:7"] * (contingency_batch_limit(self.case) + 1))
        with self.assertRaisesRegex(ValueError, "distinct"):
            run_contingencies(self.case, {}, ["branch:7", "branch:7"])
        with self.assertRaisesRegex(ValueError, "already out"):
            run_contingencies(self.case, {"branch:7": False}, ["branch:7"])
        with self.assertRaisesRegex(ValueError, "Invalid service edit"):
            solve_case(self.case, {"branch:99": True})
        with self.assertRaisesRegex(ValueError, "Invalid service edit"):
            solve_case(self.case, {"branch:7": 1})

    def test_source_mva_rating_uses_larger_terminal(self) -> None:
        self.case.branches.loc[0, ["rating_basis", "rating_mva"]] = ["mva", 10.]
        result = solve_case(self.case)["branches"][0]
        expected = max(np.hypot(result["p_from_mw"], result["q_from_mvar"]),
                       np.hypot(result["p_to_mw"], result["q_to_mvar"]))
        self.assertAlmostEqual(result["loading_percent"], expected * 10)


class PublicEquivalentTests(unittest.TestCase):
    def test_9241_bus_base_and_selected_outage(self) -> None:
        """Exercise the public library and study entry points with the same case and limits as the GUI."""
        case = load_demo("pegase9241")
        limits = StudyLimits(min_kv_exclusive=100.)
        base = solve_case(case, limits=limits)
        post, = run_contingencies(case, {}, ["line:0"], limits=limits)
        for report in (base, post):
            self.assertEqual(report["status"], "converged", report["diagnostics"])
            self.assertEqual(len(report["buses"]), 9241)
            self.assertEqual(len(report["branches"]), 16049)
            self.assertEqual(report["summary"]["monitored_buses"], 9241)
            self.assertEqual(report["summary"]["monitored_branches"], 0)
            self.assertEqual(report["summary"]["unsupplied_buses"], 0)
        self.assertEqual([base["summary"][k] for k in ("low_buses", "high_buses")], [283, 1457])
        self.assertEqual([post["summary"][k] for k in ("low_buses", "high_buses")], [59, 1456])
        tripped = next(b for b in post["branches"] if b["branch_id"] == "line:0")
        self.assertEqual(tripped["thermal_status"], "Out of service")
