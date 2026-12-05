"""Physics and entity-contract checks for the intact DC thermal reference."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
from typing import Any
import unittest

import numpy as np

from GNN.thermal_reference import DCThermalReference


@unittest.skipUnless(importlib.util.find_spec("pandapower"), "requires requirements-ac.txt")
class ThermalReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import pandapower as pp

        net = pp.create_empty_network(sn_mva=100)
        # Nonconsecutive IDs. X of each path segment is 0.10 pu on the system base.
        a, b, c = [pp.create_bus(net, vn_kv=100, index=i) for i in (80, 33, 91)]
        pp.create_ext_grid(net, a)
        for left, right, row in [(a, c, 72), (c, b, 5)]:
            pp.create_line_from_parameters(net, left, right, index=row, length_km=2, parallel=2,
                                           r_ohm_per_km=1, x_ohm_per_km=10,
                                           c_nf_per_km=10, max_i_ka=1)
        pp.create_impedance(net, b, a, rft_pu=0.005, xft_pu=0.05, sn_mva=50, index=16)
        net.line["source_rate_a_mva"] = [10., 30.]
        net.impedance["source_rate_a_mva"] = [40.]
        net.line["source_branch_row"] = [1, 2]
        net.impedance["source_branch_row"] = [0]
        pp.create_load(net, b, p_mw=10., q_mvar=3., index=65)
        pp.create_load(net, a, p_mw=2., q_mvar=1., index=7)
        pp.runpp(net, numba=False)
        cls.base = net

    @staticmethod
    def _pq(net: Any) -> np.ndarray:
        return np.vstack([net["res_" + kind].loc[net[kind].index, [
            "p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"]].to_numpy()
                          for kind in ("line", "impedance")])

    def test_three_bus_incremental_transfer_and_slack_balance(self) -> None:
        model = DCThermalReference.from_solved_base(self.base)
        self.assertEqual(model.entity_ids, ("line:72", "line:5", "impedance:16"))
        scenario = deepcopy(self.base)
        # 30 MW additional demand at B. Equal X gives 10 MW on each edge of
        # A-C-B and 20 MW on the direct path, oriented from B back toward A.
        scenario.load.loc[65, "scaling"] = 4.
        scenario.load.loc[7, "p_mw"] = 757.  # load at the reference bus stays local
        scenario.load.loc[65, "q_mvar"] = 20.  # reactive schedule outside the DC model
        scenario.pop("res_line")
        scenario.pop("res_impedance")
        scenario.pop("res_bus")
        scenario.converged = False
        pf, qf, pt, qt = self._pq(self.base).T
        dpf = np.array([10., 10., -20.])
        expected = (100 * np.maximum(np.hypot(pf + dpf, qf), np.hypot(pt - dpf, qt))
                    / np.array([10., 30., 40.]))
        np.testing.assert_allclose(model.predict(scenario, model.entity_ids), expected, atol=1e-13)

    def test_rejects_changes_to_source_order_topology_and_ratings(self) -> None:
        model = DCThermalReference.from_solved_base(self.base)
        scenario = deepcopy(self.base)
        with self.assertRaisesRegex(ValueError, "entity IDs"):
            model.predict(scenario, model.entity_ids[::-1])
        for table, field, value in (("line", "source_rate_a_mva", 1.),
                                    ("impedance", "in_service", False),
                                    ("impedance", "xtf_pu", 0.9),
                                    ("line", "from_bus", 33)):
            with self.subTest(table=table, field=field):
                modified = deepcopy(scenario)
                modified[table].loc[modified[table].index[0], field] = value
                with self.assertRaisesRegex(ValueError, f"Fixed {table}"):
                    model.predict(modified)
        scenario.bus = scenario.bus.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "Fixed bus"):
            model.predict(scenario)
        bad = deepcopy(self.base)
        bad.line.loc[72, "source_branch_row"] = 0
        with self.assertRaisesRegex(ValueError, "uniquely identify"):
            DCThermalReference.from_solved_base(bad)

    def test_dc_solve_cannot_substitute_for_ac_base(self) -> None:
        import pandapower as pp

        dc_only = deepcopy(self.base)
        pp.rundcpp(dc_only, numba=False)
        with self.assertRaisesRegex(ValueError, "converged multi-bus AC"):
            DCThermalReference.from_solved_base(dc_only)

    def test_pinned_activs_zero_change_and_independent_dc_delta(self) -> None:
        import pandapower as pp

        from GNN.activs_source import load_activs, sample_group

        source = Path(__file__).resolve().parents[1] / "runs/reference/ieee/case_ACTIVSg2000.m"
        if not source.is_file():
            self.skipTest("download the pinned MATPOWER benchmark file to run the full-case check")
        base, metadata = load_activs(source)
        model = DCThermalReference.from_solved_base(base)
        ratings = np.r_[base.line.source_rate_a_mva, base.impedance.source_rate_a_mva]
        pf, qf, pt, qt = self._pq(base).T
        expected_base = 100 * np.maximum(np.hypot(pf, qf), np.hypot(pt, qt)) / ratings
        self.assertEqual(len(expected_base), 3206)
        np.testing.assert_array_equal(model.predict(base), expected_base)
        np.testing.assert_array_equal(model.zero_change_loading_percent, expected_base)
        scheduled, _, _ = sample_group(base, metadata, seed=2024, index=0)
        predicted = model.predict(scheduled)
        # Independent non-AC check: two separate PYPOWER/pandapower DC dispatch solves.
        pp.rundcpp(base, numba=False)
        pp.rundcpp(scheduled, numba=False)
        delta = self._pq(scheduled)[:, 0] - self._pq(base)[:, 0]
        self.assertGreater(np.abs(delta).max(), 1)
        expected = 100 * np.maximum(np.hypot(pf + delta, qf), np.hypot(pt - delta, qt)) / ratings
        np.testing.assert_allclose(predicted, expected, atol=1e-8, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
