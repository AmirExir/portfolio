"""Numeric thermal checkpoint, inclusive alert and rejected-solution behavior."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import torch
from torch_geometric.data import Data

from GNN.activs_source import SOURCE_SHA256
from GNN.activs_thermal_features import FEATURES, THERMAL_ARCHITECTURE, THERMAL_TARGET, code_hashes
from GNN.gnn_clean import ResidualSAGE
from GNN.model_artifact import FORMAT_VERSION, pack_state, read_state
from GNN.predict_activs_thermal import predict, restore_thermal


class ThermalPredictionTests(unittest.TestCase):
    def setUp(self):
        self.model = ResidualSAGE(len(FEATURES))
        for param in self.model.parameters():
            param.data.zero_()
        self.meta = dict(format_version=FORMAT_VERSION, architecture=THERMAL_ARCHITECTURE,
                         source_case_sha256=SOURCE_SHA256, target=THERMAL_TARGET, feature_names=FEATURES,
                         feature_and_training_code_sha256=code_hashes(), validation_cutoff=.5,
                         dc_validation_cutoff_percent=99., seed=1, split_ids={"test":["intact-000003"]})

    def test_numeric_checkpoint_and_contract(self):
        model, _ = read_state(pack_state(self.model, self.meta), restore_thermal)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(self.model.parameters(),model.parameters())))
        for field, wrong in (("source_case_sha256", ""), ("feature_names", []),
                             ("dc_validation_cutoff_percent", 0), ("validation_cutoff", 2)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                restore_thermal(dict(self.meta, **{field:wrong}))

    def test_no_scenario_result_needed_and_nonconvergence_is_explicit(self):
        graph = Data(x=torch.zeros(2,len(FEATURES)), edge_index=torch.tensor([[0,1],[1,0]]),
                     scenario_id="intact-000003", physics_loading=torch.tensor([99.,101.],dtype=torch.float64))
        case = MagicMock()
        case.scheduled.side_effect = lambda *args: (graph, object(), object(), {"demand_mw":100})
        case.branches.side_effect = lambda: pd.DataFrame({"matpower_branch_row_1based":[1,2]})
        with tempfile.TemporaryDirectory() as path, patch("GNN.predict_activs_thermal.ThermalStudyCase", return_value=case):
            model = Path(path)/"test.gmodel"
            model.write_bytes(pack_state(self.model,self.meta))
            with patch("GNN.predict_activs_thermal.solve") as verifier:
                plain = predict(model,Path("unused"),1,3)
                verifier.assert_not_called()
            with patch("GNN.predict_activs_thermal.solve",
                       side_effect=lambda net,units,p,record: record.update(status="ac_nonconverged")):
                checked = predict(model,Path("unused"),1,3,True)
        self.assertEqual(plain.gnn_alarm.tolist(),[True,True])
        self.assertEqual(plain.dc_validation_alarm.tolist(),[True,True])
        self.assertEqual(plain.dc_physical_alarm.tolist(),[False,True])
        self.assertTrue((plain.model_group_membership == "test").all())
        self.assertTrue((checked.verification_status == "ac_nonconverged").all())
        self.assertTrue(checked.verified_ac_thermal_violation.isna().all())
        self.assertTrue(plain.uncalibrated_gnn_violation_score.equals(checked.uncalibrated_gnn_violation_score))
