"""Conditional public IEEE benchmark criteria and monitored-entity regressions."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data

from GNN.gnn_clean import train_gnn_multi_graph
from GNN.generate_dataset import generate
from GNN.ieee_benchmark import SOLVER, _features, _rts_dispatch, _rated_thermal, voltage_screen
from GNN.activs_source import load_activs


class ScreeningTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pandapower"), "requires solver from requirements-ac.txt")
    def test_synthetic_input_requires_exact_case_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "case.m"
            path.write_text("not the source case")
            with self.assertRaisesRegex(ValueError, "matching the published study hash"):
                load_activs(path)

    @unittest.skipUnless(importlib.util.find_spec("pandapower"), "requires solver from requirements-ac.txt")
    def test_unit_ratio_cross_voltage_branch_participates_in_graph_and_thermal_screen(self):
        import pandapower as pp
        net = pp.create_empty_network(sn_mva=100.0, f_hz=60)
        hv, middle, lv = [pp.create_bus(net, kv) for kv in (230.0, 230.0, 115.0)]
        pp.create_ext_grid(net, hv)
        first = pp.create_line_from_parameters(net, hv, middle, 1.0, 0.1, 0.5, 0.0, 1.0)
        second = pp.create_impedance(net, middle, lv, rft_pu=0.005, xft_pu=0.05, sn_mva=100.0)
        pp.create_load(net, lv, p_mw=50, q_mvar=10)
        net.line.loc[first, "source_rate_a_mva"] = 100
        net.impedance.loc[second, "source_rate_a_mva"] = 40
        x, edges, a, b = _features(net, 1.0, False)
        self.assertEqual(edges.tolist(), [[hv, middle, middle, lv], [middle, lv, hv, middle]])
        pp.runpp(net, **SOLVER)
        graph, loading = _rated_thermal(net, x, a, b, "activsg2000")
        self.assertEqual(graph.entity_ids, [f"line:{first}", f"impedance:{second}"])
        self.assertEqual(graph.y.tolist(), [0, 1])
        reference = net.res_impedance.iloc[0]
        expected = 100 * max(np.hypot(reference.p_from_mw, reference.q_from_mvar),
                             np.hypot(reference.p_to_mw, reference.q_to_mvar)) / 40
        self.assertAlmostEqual(loading[1], expected)
    def test_legacy_export_rejects_existing_directory_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            existing = dest / "bus_scenarios.csv"
            existing.write_text("protected original")
            with self.assertRaisesRegex(FileExistsError, "new output directory"):
                generate(dest, scenarios=1)
            self.assertEqual(existing.read_text(), "protected original")

    @unittest.skipUnless(importlib.util.find_spec("pandapower"), "requires solver from requirements-ac.txt")
    def test_legacy_export_accounts_for_rejected_scenario(self):
        import pandapower as pp
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "legacy"
            with patch.object(pp, "runpp", side_effect=pp.LoadflowNotConverged("fixture")), self.assertLogs():
                report = generate(dest, scenarios=2)
            self.assertEqual(report["accepted"], 0)
            self.assertEqual([s["status"] for s in report["scenarios"]], ["nonconverged"] * 2)
            self.assertTrue((dest / "legacy_run.json").is_file())
            self.assertFalse((dest / "bus_scenarios.csv").exists())

    def test_polarity_voltage_level_condition_and_numerical_equality(self):
        vm = np.array([0.94, 0.95, 1.05 + 1e-12, 1.051, 0.90, 0.899])
        kv = np.array([138, 100, 99, 345, 138, 138])
        flags, mask = voltage_screen(vm, kv, False)
        self.assertEqual(mask.tolist(), [True, False, False, True, True, True])
        self.assertEqual(flags.tolist(), [True, False, False, True, True, True])
        self.assertEqual(voltage_screen(vm, kv, True)[0].tolist(), [False, False, False, True, False, True])

    def test_held_out_scoring_and_class_counts_exclude_unmonitored_nodes(self):
        torch.set_num_threads(1)
        graphs = [Data(x=torch.ones(3, 1), y=torch.tensor([0, 1, 1]),
                       edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
                       class_count=2, scenario_id=str(i), monitor_mask=torch.tensor([True, False, False]))
                  for i in range(10)]
        _, history = train_gnn_multi_graph(graphs, epochs=1)
        result = history.attrs["evaluation"]
        self.assertEqual(result["missing_training_classes"], [1])
        self.assertEqual(result["test"]["per_class"]["1"]["support"], 0.0)
        self.assertEqual(result["test"]["per_class"]["0"]["support"], 2.0)
        self.assertEqual(result["entity_baseline"]["total_test_rows"], 2)
        graphs[0].monitor_mask[:] = False
        with self.assertRaisesRegex(ValueError, "monitor_mask"):
            train_gnn_multi_graph(graphs, epochs=1)

    @unittest.skipUnless(importlib.util.find_spec("pandapower"), "requires solver from requirements-ac.txt")
    def test_rts24_terminal_mva_units_and_feasible_mw_schedule(self):
        import pandapower as pp
        import pandapower.networks as pn
        net = pn.case24_ieee_rts()
        _rts_dispatch(net, 1.0, np.random.default_rng(7))
        self.assertAlmostEqual(float((net.load.p_mw * net.load.scaling).sum()), 2850.0)
        for units in (net.gen, net.sgen):
            self.assertTrue(((units.min_p_mw <= units.p_mw) & (units.p_mw <= units.max_p_mw)).all())
        x, edges, a, b = _features(net, 1.0, False)
        pp.runpp(net, **SOLVER)
        graph, loading = _rated_thermal(net, x, a, b, "case24_ieee_rts")
        self.assertEqual(edges.size(1), 2 * (33 + 5))
        self.assertEqual(graph.num_nodes, 38)
        ends = net.res_line.iloc[0]
        expected = 100 * max(np.hypot(ends.p_from_mw, ends.q_from_mvar),
                             np.hypot(ends.p_to_mw, ends.q_to_mvar)) / 175.0
        self.assertAlmostEqual(loading[0], expected)
        self.assertEqual(graph.y[0].item(), int(expected > 100.00000001))


if __name__ == "__main__":
    unittest.main()
