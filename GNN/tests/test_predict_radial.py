"""End-to-end public-feeder inference checks using a tiny fitted AC training case."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from GNN.ac_benchmark import generate_study, solve_operating_point
from GNN.predict_radial import main, predict_feeder, predict_operating_points
from GNN.public_feeder import apply_dispatch, input_graphs, load_public_feeder, sample_dispatch
from GNN.residual_screen import fit_screen, save_screen


@unittest.skipUnless(importlib.util.find_spec('pandapower'), 'requires optional GNN/requirements-ac.txt')
class RadialPredictionTests(unittest.TestCase):
    def test_batch_reuses_one_case_and_one_ac_verification_for_both_targets(self) -> None:
        torch.set_num_threads(1)
        study = generate_study("cigre_mv", 10, 91)
        with tempfile.TemporaryDirectory() as directory:
            models = []
            for mode in ("voltage", "thermal"):
                screen, _ = fit_screen(study.graphs[mode], 1, 20)
                model = Path(directory) / f"{mode}.gmodel"
                save_screen(model, screen, "cigre_mv", mode, study.metadata["source_case_sha256"])
                models.append(model)
            with (patch("GNN.predict_radial.load_public_feeder", wraps=load_public_feeder) as load,
                  patch("GNN.predict_radial.solve_operating_point", wraps=solve_operating_point) as verify):
                batch = list(predict_operating_points(models, "cigre_mv", seed=91, count=2, verify_ac=True))
            self.assertEqual(load.call_count, 1)
            self.assertEqual(verify.call_count, 2)
            for i, outputs in enumerate(batch):
                for path, mode in zip(models, ("voltage", "thermal")):
                    one = predict_feeder(path, "cigre_mv", seed=91, scenario_index=i, verify_ac=True)
                    pd.testing.assert_frame_equal(one.drop(columns="predicted_at_utc"),
                                                  outputs[mode].drop(columns="predicted_at_utc"))
                    self.assertNotEqual(one.training_run_split.iloc[0], "external")
            with self.assertRaisesRegex(ValueError, "distinct target"):
                next(predict_operating_points([models[0], models[0]], "cigre_mv", seed=93))

    def test_saved_screen_label_free_inference_and_verified_cli(self) -> None:
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        study = generate_study('cigre_mv', 10, 707)
        fresh = generate_study('cigre_mv', 1, 809)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for mode, unit in (('voltage', 'vm_pu'), ('thermal', 'loading_percent')):
                with self.subTest(mode=mode):
                    screen, _ = fit_screen(study.graphs[mode], 1, 30)
                    model = root / f'{mode}.gmodel'
                    save_screen(model, screen, 'cigre_mv', mode, study.metadata['source_case_sha256'])
                    with patch('GNN.predict_radial.solve_operating_point', side_effect=AssertionError('unexpected solve')):
                        rows = predict_feeder(model, 'cigre_mv', seed=809)
                    self.assertNotIn(f'ac_{unit}', rows)
                    self.assertEqual(set(rows.model_sha256), {hashlib.sha256(model.read_bytes()).hexdigest()})
                    self.assertEqual(set(rows.ac_verified), {False})
                    self.assertTrue(rows.band_unbounded.all())
                    self.assertTrue(rows.review_band_intersects_violation.all())
                    out = root / f'{mode}.csv'
                    with patch('sys.argv', ['predict_radial', '--model', str(model), '--output', str(out),
                                            '--case', 'cigre_mv', '--seed', '809', '--verify-ac']):
                        main()
                    checked = pd.read_csv(out)
                    self.assertEqual(checked.entity_id.tolist(), fresh.graphs[mode][0].entity_ids)
                    np.testing.assert_allclose(checked[f'ac_{unit}'], fresh.graphs[mode][0].physical_target)
                    np.testing.assert_allclose(checked[f'predicted_{unit}'], rows[f'predicted_{unit}'])
                    with self.assertRaisesRegex(ValueError, 'trained for'):
                        predict_feeder(model, 'mv_oberrhein', seed=809)
                    invalid = root / f'{mode}-stale.gmodel'
                    save_screen(invalid, screen, 'cigre_mv', mode, '0' * 64)
                    with self.assertRaisesRegex(ValueError, 'SHA-256'):
                        predict_feeder(invalid, 'cigre_mv', seed=809)
                    if mode == 'thermal':
                        # A nonphysical negative estimate can sit entirely below the overload threshold.
                        screen.radius = 0.0
                        screen.report['radius'] = 0.0
                        narrow = root / 'narrow.gmodel'
                        save_screen(narrow, screen, 'cigre_mv', mode, study.metadata['source_case_sha256'])
                        with patch('GNN.predict_radial.device_prediction', return_value=np.full(14, -2.0)):
                            impossible = predict_feeder(narrow, 'cigre_mv', seed=809)
                        self.assertFalse(impossible.point_violation.any())
                        self.assertFalse(impossible.review_band_intersects_violation.any())
                        self.assertTrue(impossible.requires_ac_review.all())
                        feeder = load_public_feeder('cigre_mv')
                        schedule = root / 'dispatch.csv'
                        frames = []
                        for kind in ('load', 'sgen'):
                            device = feeder.net[kind][['p_mw', 'q_mvar']].copy()
                            device['entity_id'] = [f'{kind}:{i}' for i in device.index]
                            frames.append(device)
                        pd.concat(frames).to_csv(schedule, index=False)
                        simulated_reference = np.r_[101., np.full(13, 40.)]
                        with patch('GNN.predict_radial.device_prediction', return_value=np.full(14, 40.0)):
                            custom = predict_feeder(narrow, 'cigre_mv', dispatch_csv=schedule)
                            with patch('GNN.predict_radial.solve_operating_point',
                                       return_value=(np.ones(15), simulated_reference)):
                                missed = predict_feeder(narrow, 'cigre_mv', seed=809, verify_ac=True)
                        self.assertFalse(custom.review_band_intersects_violation.any())
                        self.assertTrue(custom.requires_ac_review.all())
                        self.assertEqual(set(custom.calibration_applicability), {'unverified_custom_dispatch'})
                        self.assertEqual(set(missed.calibration_applicability), {'generated_benchmark_population'})
                        self.assertFalse(missed.pre_solve_requires_ac_review.any())
                        np.testing.assert_array_equal(missed.requires_ac_review, simulated_reference > 100.)

    def test_device_schedule_validation_reset_and_alignment(self) -> None:
        feeder = load_public_feeder('cigre_mv')
        sample_dispatch(feeder, 12, 7)
        expected = input_graphs(feeder, 'sample')
        rows = []
        for kind in ('load', 'sgen'):
            for row in feeder.net[kind].itertuples():
                rows.append((f'{kind}:{row.Index}', row.p_mw * row.scaling, row.q_mvar * row.scaling))
        table = pd.DataFrame(rows[::-1], columns=['entity_id', 'p_mw', 'q_mvar'])
        for bad in (table.iloc[:-1], pd.concat([table, table.iloc[[0]]]), table.assign(q_mvar=np.nan),
                    table.assign(p_mw=-1.0), table.rename(columns={'entity_id': 'id'})):
            with self.assertRaises(ValueError):
                apply_dispatch(feeder, bad)
        apply_dispatch(feeder, table)
        manual = input_graphs(feeder, 'manually scheduled')
        for mode, graph in expected.items():
            self.assertNotIn('y', manual[mode])
            self.assertNotIn('physical_target', manual[mode])
            torch.testing.assert_close(manual[mode].x, graph.x)
        sample_dispatch(feeder, 12, 7)
        for mode, graph in input_graphs(feeder, 'same seed').items():
            torch.testing.assert_close(graph.x, expected[mode].x, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
