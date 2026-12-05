"""Public IEEE-13 source integrity, phase identity, labeling and reproducibility."""
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from GNN.phase_feeder import make_phase_study, sensitivity, verify_sources

SOURCE_DIR = os.environ.get("GNN_IEEE13_SOURCE_DIR")
HAS_FIXTURE = find_spec("dss") is not None and bool(SOURCE_DIR)


class PublicCaseIntegrityTests(unittest.TestCase):
    def test_modified_source_stops_before_executing_solver_commands(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("IEEE13Nodeckt.dss", "IEEELineCodes.dss", "IEEE13Node_BusXY.csv"):
                (root / name).write_text("fixture with incorrect content")
            with self.assertRaises(ValueError):
                verify_sources(root)


@unittest.skipUnless(HAS_FIXTURE, "requires DSS-Python and GNN_IEEE13_SOURCE_DIR with the pinned public feeder")
class PublicFeederPhysicsTests(unittest.TestCase):
    def test_same_seed_regenerates_phase_graphs_and_physical_targets(self) -> None:
        root = Path(SOURCE_DIR)
        seed = 52021
        first, _ = make_phase_study(root, scenarios=6, seed=seed)
        repeat, _ = make_phase_study(root, scenarios=6, seed=seed)
        self.assertEqual(len(first), 6)
        self.assertEqual(len({g.split_group_id for g in first}), len(first))
        graph = first[0]
        self.assertEqual(graph.num_nodes, 41)
        ids = list(map(str.lower, graph.entity_ids))
        self.assertEqual(len(set(ids)), 41)
        pairs = set(map(tuple, graph.edge_index.T.tolist()))
        self.assertTrue(pairs)
        self.assertTrue(all(left != right and (right, left) in pairs for left, right in pairs))
        self.assertTrue(any(ids[left].split(".")[-1] != ids[right].split(".")[-1] for left, right in pairs))
        self.assertEqual(len({idx.rsplit(".", 1)[0] for idx in ids}), 16)
        self.assertEqual({idx for idx in ids if idx.startswith("611.")}, {"611.3"})
        self.assertEqual({idx for idx in ids if idx.startswith("652.")}, {"652.1"})
        self.assertEqual({idx for idx in ids if idx.startswith("645.")}, {"645.2", "645.3"})
        # Independent unmodified-source DSS solve on this version: 0.96083 and 1.04264 pu.
        self.assertAlmostEqual(float(graph.physics_estimate[ids.index("611.3")]), 0.96083, delta=0.002)
        self.assertAlmostEqual(float(graph.physics_estimate[ids.index("675.2")]), 1.04264, delta=0.002)
        for a, b in zip(first, repeat, strict=True):
            self.assertEqual(a.scenario_id, b.scenario_id)
            self.assertEqual(a.entity_ids, graph.entity_ids)
            self.assertEqual(a.feature_names, graph.feature_names)
            torch.testing.assert_close(a.edge_index, graph.edge_index)
            torch.testing.assert_close(a.x, b.x)
            names = a.feature_names
            aggregate_schedule = torch.as_tensor(a.scheduled_kw_kvar).reshape(-1, 2).sum(dim=0)
            local = a.x[:, [names.index("local_wye_kw_share"), names.index("local_wye_kvar_share")]]
            local += a.x[:, [names.index("local_delta_kw_share"), names.index("local_delta_kvar_share")]]
            torch.testing.assert_close(local.sum(dim=0).double(), aggregate_schedule.double(), rtol=2e-6, atol=1e-4)
            torch.testing.assert_close(a.x[:, names.index("nominal_reference_vm_pu")].double(),
                                       graph.physics_estimate.double(), rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(a.physics_estimate, graph.physics_estimate)
            torch.testing.assert_close(a.physical_target, b.physical_target)
            self.assertTrue(torch.isfinite(a.physical_target).all())
            self.assertTrue((a.physical_target > 0).all())
            torch.testing.assert_close(a.y, ((a.physical_target < 0.95) | (a.physical_target > 1.05)).long())
        self.assertFalse(torch.equal(first[0].x, first[-1].x))
        self.assertFalse(torch.equal(first[0].physical_target, first[-1].physical_target))

    def test_regulator_response_is_phase_resolved(self) -> None:
        rows = sensitivity(Path(SOURCE_DIR))
        self.assertEqual([row["load_scale"] for row in rows], [0.8, 1.0, 1.2])
        for row in rows:
            self.assertTrue(row["converged"])
            self.assertEqual(set(row["voltage_by_phase"]), {"1", "2", "3"})
        self.assertEqual(rows[1]["regulator_tap_steps"], [9, 6, 9])
        self.assertEqual(rows[2]["regulator_tap_steps"], [11, 8, 11])
        phase_c = rows[2]["voltage_by_phase"]["3"]
        self.assertAlmostEqual(phase_c["min_pu"], 0.94634, delta=0.001)
        self.assertAlmostEqual(phase_c["max_pu"], 1.06846, delta=0.001)



if __name__ == "__main__":
    unittest.main()
