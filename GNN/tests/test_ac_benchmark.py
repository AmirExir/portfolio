"""Engineering regressions for optional public balanced-AC training data."""
import importlib.util
import unittest

import numpy as np
import torch

from GNN.ac_benchmark import SOLVER_SETTINGS, generate_study, solved_targets, violation_mask
from GNN.radial_features import build_radial_grid, operating_features


class CriteriaTests(unittest.TestCase):
    def test_study_boundary_convention(self) -> None:
        np.testing.assert_array_equal(violation_mask("voltage", np.array([.949, .95, 1.0, 1.05, 1.051])),
                                      [True, False, False, False, True])
        np.testing.assert_array_equal(violation_mask("thermal", np.array([99.9, 100, 100.1])), [False, False, True])
        with self.assertRaisesRegex(ValueError, "finite"):
            violation_mask("thermal", np.array([np.nan]))


@unittest.skipUnless(importlib.util.find_spec("pandapower"), "requires optional GNN/requirements-ac.txt")
class AcBenchmarkTests(unittest.TestCase):
    def test_independent_two_bus_power_flow(self) -> None:
        import pandapower as pp

        net = pp.create_empty_network(sn_mva=1)
        source = pp.create_bus(net, vn_kv=20, index=10)
        sink = pp.create_bus(net, vn_kv=20, index=90)
        pp.create_ext_grid(net, bus=source, vm_pu=1.0)
        pp.create_line_from_parameters(net, source, sink, length_km=1.0, r_ohm_per_km=0.4,
                                       x_ohm_per_km=0.2, c_nf_per_km=0, max_i_ka=.08)
        pp.create_load(net, sink, p_mw=2, q_mvar=1)
        grid = build_radial_grid(net)
        inputs, branches = operating_features(net, grid)
        # V_s and the series impedance drop are in phase because X/R equals Q/P.
        # For a constant PQ sink, V_r = 1 - (R P + X Q)/(V_base^2 V_r).
        drop = (0.4 * 2 + 0.2 * 1) / 20**2
        receive_pu = (1 + np.sqrt(1 - 4 * drop)) / 2
        current_ka = np.hypot(2, 1) / (np.sqrt(3) * 20 * receive_pu)
        pp.runpp(net, **SOLVER_SETTINGS)
        vm, loading = solved_targets(net, grid)
        np.testing.assert_allclose(vm, [1.0, receive_pu], atol=1e-8, rtol=0)
        np.testing.assert_allclose(loading, [100 * current_ka / .08], atol=1e-6, rtol=0)
        np.testing.assert_allclose(inputs[:, -1], [1.0, 1 - drop])
        self.assertAlmostEqual(branches[0, -1], 100 * current_ka * receive_pu / .08)
        net.res_bus['vm_pu'] = np.nan
        net.res_line['loading_percent'] = 99999
        after_bus, after_branch = operating_features(net, grid)
        np.testing.assert_array_equal(after_bus, inputs)
        np.testing.assert_array_equal(after_branch, branches)
        with self.assertRaisesRegex(ValueError, "invalid solved value"):
            solved_targets(net, grid)

    def test_reproducible_case_counts_features_and_target_alignment(self) -> None:
        for case, buses, lines, trafos in (("mv_oberrhein", 320, 175, 143),
                                          ("mv_oberrhein_mv", 179, 175, 2), ("cigre_mv", 15, 12, 2)):
            with self.subTest(case=case):
                study = generate_study(case, scenarios=2, seed=202)
                repeated = generate_study(case, scenarios=1, seed=202)
                self.assertEqual(study.metadata['through_connected_inventory'], {'line': lines, 'trafo': trafos})
                for mode, count in (("voltage", buses), ("thermal", lines + trafos)):
                    graph, another = study.graphs[mode]
                    self.assertEqual(graph.num_nodes, count)
                    self.assertEqual(len(set(graph.entity_ids)), count)
                    self.assertEqual(graph.feature_names[-1], 'radial_estimate_vm_pu' if mode == 'voltage'
                                     else 'radial_estimate_loading_pct')
                    np.testing.assert_array_equal(graph.y, violation_mask(mode, graph.physical_target.numpy()))
                    torch.testing.assert_close(graph.x[:, -1].double(), graph.physics_estimate, atol=1e-5, rtol=1e-6)
                    torch.testing.assert_close(graph.physical_target, repeated.graphs[mode][0].physical_target)
                    torch.testing.assert_close(graph.x, repeated.graphs[mode][0].x)
                    self.assertNotEqual(graph.split_group_id, another.split_group_id)
                graph = study.graphs['thermal'][0]
                self.assertEqual(sum(key.startswith('trafo:') for key in graph.entity_ids), trafos)
                self.assertEqual(study.graphs['voltage'][0].edge_index.shape[1], 2 * (lines + trafos))


if __name__ == '__main__':
    unittest.main()
