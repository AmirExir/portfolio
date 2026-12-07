"""Coverage for source-aligned, pre-solve features and paired continuous AC labels."""
from __future__ import annotations

import importlib.util
from io import StringIO
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("pandapower"), "requires GNN/requirements-ac.txt")
class ResidualDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from GNN.activs_thermal_features import ThermalStudyCase
        cls.source = Path(__file__).resolve().parents[1] / "demo/ieee/case_ACTIVSg2000.m"
        cls.study = ThermalStudyCase(cls.source)

    def test_loading_uses_the_larger_terminal_and_preserves_batches(self) -> None:
        from GNN.activs_residual_data import loading_percent
        pair = np.array([[0, 5, 6, -8], [30, 40, -5, 5]])
        np.testing.assert_array_equal(loading_percent(np.stack([pair, 2 * pair]), np.array([5, 100])),
                                      [[200, 50], [400, 100]])
        with self.assertRaises(ValueError):
            loading_percent(pair, np.array([5, 0]))

    def test_replay_requires_the_exact_partition_of_previously_accepted_groups(self) -> None:
        from GNN.activs_residual_replay import DEMO, _read_confirmation
        directory = DEMO / "thermal"
        with ZipFile(directory / "activsg2000-thermal.gmodel") as package:
            contract = json.loads(package.read("contract.json"))
        source = directory / "activsg2000-confirmation.json.gz"
        accepted, _, _ = _read_confirmation(source, contract)
        self.assertEqual(len(accepted), 365)
        train, test = (contract["split_ids"][split] for split in ("train", "test"))
        train[0] = test[0]
        with self.assertRaisesRegex(ValueError, "partitions"):
            _read_confirmation(source, contract)

    def test_inputs_ignore_scenario_results_and_recover_the_original_classifier_inputs(self) -> None:
        from GNN.activs_residual_data import FEATURE_NAMES, loading_percent, scheduled_inputs
        from GNN.activs_thermal_features import FEATURES
        seed, index = 731205, 152
        x, prior, _, _, _ = scheduled_inputs(self.study, seed, index)
        graph, scheduled, p, record = self.study.scheduled(seed, index)
        np.testing.assert_array_equal(x[:, :len(FEATURES)], graph.x.numpy())
        self.assertEqual(x.shape, (3206, len(FEATURE_NAMES)))
        np.testing.assert_allclose(loading_percent(prior, self.study.branches().source_rate_a_mva.to_numpy()),
                                   graph.physics_loading.numpy(), atol=1e-11)
        for name in list(scheduled):
            if name.startswith("res_"):
                del scheduled[name]
        scheduled.converged = False
        with patch.object(self.study, "scheduled", return_value=(graph, scheduled, p, record)):
            unseen_x, unseen_prior, _, _, _ = scheduled_inputs(self.study, seed, index)
        np.testing.assert_array_equal(unseen_x, x)
        np.testing.assert_array_equal(unseen_prior, prior)

    def test_accepted_target_replays_original_overload_and_preserves_signs(self) -> None:
        from GNN.activs_residual_data import loading_percent, terminal_targets
        from GNN.activs_thermal_probe import solve
        graph, net, p, record = self.study.scheduled(731205, 152)
        with self.assertRaisesRegex(ValueError, "accepted"):
            terminal_targets(self.study, net, record)
        solve(net, self.study.units, p, record)
        truth = terminal_targets(self.study, net, record)
        self.assertEqual(truth.shape, (len(graph.x), 4))
        # Check every terminal pair against the original numeric MATPOWER rows.
        table = re.search(r"^mpc\.branch = \[\n(.*?)^\];", self.source.read_text(), re.M | re.S)
        self.assertIsNotNone(table)
        rows = self.study.branches()
        raw = np.loadtxt(StringIO(table[1].replace(";", "")))[rows.matpower_branch_row_1based.to_numpy() - 1]
        np.testing.assert_array_equal(rows[["source_from_bus", "source_to_bus"]].to_numpy(), raw[:, :2])
        np.testing.assert_array_equal(rows.source_rate_a_mva, raw[:, 5])
        rates = loading_percent(truth, raw[:, 5])
        self.assertAlmostEqual(float(rates.max()), 100.078, places=3)
        self.assertEqual(rows.matpower_branch_row_1based[rates > 100 + 1e-8].tolist(), [2389])
        # Independent signed powers from the nodal phasors and admittance matrices.
        internal = net._ppc["internal"]
        voltage = internal["V"]
        endpoints = net._ppc["branch"][:, :2].astype(int)
        order = np.concatenate([np.arange(*net._pd2ppc_lookups["branch"][kind]) for kind in ("line", "impedance")])
        np.testing.assert_array_equal(endpoints[order], net._pd2ppc_lookups["bus"][raw[:, :2].astype(int)])
        sf = net.sn_mva * voltage[endpoints[:, 0]] * np.conj(internal["Yf"] @ voltage)
        st = net.sn_mva * voltage[endpoints[:, 1]] * np.conj(internal["Yt"] @ voltage)
        np.testing.assert_allclose(truth, np.column_stack([sf.real, sf.imag, st.real, st.imag])[order], atol=1e-8)
        with self.assertRaisesRegex(ValueError, "disagree"):
            terminal_targets(self.study, net, {**record, "positive_branch_indices": []})


if __name__ == "__main__":
    unittest.main()
