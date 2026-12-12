"""Synthetic Texas project-hour training-domain, branch identity and AC-comparison checks."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any
import unittest

import numpy as np
import pandas as pd

from GNN.activs_residual_data import FEATURE_NAMES, scheduled_inputs
from GNN.aeg_case import load_demo
from GNN.aeg_interconnection import demand_for_project, solve_interconnection_snapshot
from GNN.aeg_interconnection_tx_thermal import _ProjectHour, _aligned_actual, texas_thermal_comparison
from GNN.aeg_workspace import Workspace


class TexasThermalProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ws = Workspace(load_demo("activsg2000"))
        cls.inputs = dict(bus_id=1001, peak_mw=25., power_factor=.95,
                          profile=[dict(hour=1, background_factor=1., project_fraction=1.)])
        cls.reference = solve_interconnection_snapshot(cls.ws, bus_id=1001, requested_mw=25.,
                                                      power_factor=.95, background_factor=1.)

    def test_intact_residual_scores_every_source_circuit_against_ac(self) -> None:
        result = texas_thermal_comparison(self.inputs, 1, "cpu", self.reference)
        self.assertEqual(result["assessed"], 3206)
        self.assertAlmostEqual(result["mae"], .10394, places=4)
        self.assertAlmostEqual(result["physics_prior_mae"], .008459, places=5)
        self.assertEqual(result["in_range"], 3206)
        self.assertIsNone(result["violation_f1"])
        self.assertEqual(result["checkpoint_sha256"], "c6a4c1aed5179f9f230a74527753c7495f2e609a6c343e423a747b5f525fead0")

    def test_per_bus_equivalence_to_independent_pq_overlay_and_empty_poi(self) -> None:
        demand = demand_for_project(1001, 7., .8, .97)
        study = _ProjectHour(demand)
        _, merged, _, _ = study.scheduled(0, 0)
        separate = deepcopy(study.base)
        demand.apply(separate, {row.equipment_id: row for row in self.ws.case.equipment.itertuples()})
        def aggregate(net: Any) -> pd.DataFrame:
            loads = net.load.loc[net.load.in_service]
            return loads[["p_mw", "q_mvar"]].mul(loads.scaling, axis=0).groupby(loads.bus).sum()
        np.testing.assert_array_equal(aggregate(merged).index, aggregate(separate).index)
        np.testing.assert_allclose(aggregate(merged), aggregate(separate), rtol=1e-13, atol=1e-13)
        self.assertEqual(len(merged.load), len(study.base.load))
        empty = next(i for i in study.base.bus.index if i not in set(study.base.load.bus))
        study.demand = demand_for_project(int(empty), 7., .8, 1.)
        with self.assertRaisesRegex(ValueError, "existing active constant-PQ"):
            study.scheduled(0, 0)

    def test_selected_radial_load_bus_with_one_ac_overload(self) -> None:
        inputs = {**self.inputs, "bus_id": 2132, "peak_mw": 24.}
        reference = solve_interconnection_snapshot(self.ws, bus_id=2132, requested_mw=24.,
                                                  power_factor=.95, background_factor=1.)
        expected = [r["branch_id"] for r in reference["branches"] if r["thermal_status"] == "Overloaded"]
        thermal = texas_thermal_comparison(inputs, 1, "cpu", reference)
        self.assertEqual(len(expected), 1)
        self.assertEqual(thermal["detected_branch_ids"], expected)
        self.assertEqual((thermal["false_alerts"], thermal["missed"], thermal["violation_f1"]), (0, 0, 1.))

    def test_headroom_schedule_reaches_terminal_features_and_dc_prior(self) -> None:
        demand = demand_for_project(1001, 25., .95, 1.01)
        study = _ProjectHour(demand, dispatch="headroom")
        features, prior, net, schedule, _ = scheduled_inputs(study, 0, 0)
        base = study.units["base_p"]
        self.assertAlmostEqual(schedule.sum(), base.sum() * (1.01 + 25. / study.source["source_total_load_mw"]))
        by_bus = np.zeros(len(net.bus))
        for table, (positions, rows) in study.units["members"].items():
            devices = net[table].loc[rows]
            if table == "ext_grid":
                np.testing.assert_array_equal(schedule[positions], base[positions])
            else:
                np.testing.assert_allclose(devices.p_mw, schedule[positions])
                np.testing.assert_allclose(study.base[table].loc[rows, "p_mw"], base[positions])
            np.add.at(by_bus, net.bus.index.get_indexer(devices.bus), schedule[positions])
        for side, indices in (("from", study.a), ("to", study.b)):
            np.testing.assert_allclose(features[:, FEATURE_NAMES.index(f"{side}_scheduled_gen_mw")],
                                       by_bus[indices], rtol=1e-6)
        np.testing.assert_allclose(features[:, FEATURE_NAMES.index("system_scheduled_gen_mw")], schedule.sum(),
                                   rtol=1e-6)
        _, fixed_prior, _, _, _ = scheduled_inputs(_ProjectHour(demand), 0, 0)
        self.assertFalse(np.allclose(prior, fixed_prior))

    def test_headroom_comparison_requires_matching_ac_schedule(self) -> None:
        inputs = {**self.inputs, "dispatch": "headroom"}
        reference = solve_interconnection_snapshot(self.ws, bus_id=1001, requested_mw=25.,
                                                  power_factor=.95, background_factor=1., dispatch="headroom")
        result = texas_thermal_comparison(inputs, 1, "cpu", reference)
        self.assertEqual(result["assessed"], 3206)
        self.assertEqual(result["scheduled_inputs"]["dispatch"], "headroom")
        self.assertEqual(result["scheduled_inputs"]["schedule_sha256"], reference["dispatch_summary"]["schedule_sha256"])
        for mismatch in (self.reference, dict(reference, dispatch_summary={}),
                         dict(reference, dispatch_summary={"schedule_sha256": "0" * 64})):
            with self.assertRaisesRegex(ValueError, "dispatch"):
                texas_thermal_comparison(inputs, 1, "cpu", mismatch)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            texas_thermal_comparison(self.inputs, 1, "cpu", reference)

    def test_source_identity_rating_and_measured_loading_checked_before_scoring(self) -> None:
        rows = _ProjectHour(demand_for_project(1001, 25., .95, 1.)).branches()
        actual = _aligned_actual(rows, self.reference)
        reordered = dict(self.reference, branches=list(reversed(self.reference["branches"])))
        self.assertTrue(actual.equals(_aligned_actual(rows, reordered)))
        for change in ({"branch_id": "branch:99999"}, {"from_bus": 99999}, {"rating_mva": 11111.},
                       {"source_row": 99999}, {"loading_percent": 12345.}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _aligned_actual(rows, {**self.reference, "branches": [
                    {**self.reference["branches"][0], **change}, *self.reference["branches"][1:]]})

    def test_mismatched_hour_outage_or_source_bounds_declined(self) -> None:
        different = asdict(demand_for_project(1001, 26., .95, 1.))
        for change in (dict(outage="branch:1"), dict(demand_overlay=different), dict(status="failed"),
                       dict(source_limit_violations=[{"equipment_id": "test"}])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "matching the proposed hour"):
                texas_thermal_comparison(self.inputs, 1, "cpu", {**self.reference, **change})
