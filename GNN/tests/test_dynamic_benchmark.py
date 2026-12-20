"""Deterministic checks of transient trajectory and modal metrics."""
from types import SimpleNamespace
import unittest

import numpy as np

from GNN.dynamic_benchmark import count_poles, modal_damping, trace_columns, voltage_recovery


class DynamicMetricTests(unittest.TestCase):
    def test_selected_columns_keep_device_order_and_reject_missing_channels(self) -> None:
        system = SimpleNamespace(Output=SimpleNamespace(n=2, yidx=[4, 5, 8], xidx=[0, 3]))
        voltage = SimpleNamespace(a=[8, 4], v_code="y")
        np.testing.assert_array_equal(trace_columns(system, voltage), [2, 0])
        speed = SimpleNamespace(a=[3], v_code="x")
        np.testing.assert_array_equal(trace_columns(system, speed), [1])
        for address in (6, 9):
            with self.subTest(address=address), self.assertRaisesRegex(RuntimeError, "every requested"):
                trace_columns(system, SimpleNamespace(a=[address], v_code="y"))
        system.Output.n = 0
        np.testing.assert_array_equal(trace_columns(system, voltage), [8, 4])

    def test_recovery_windows_and_later_dip(self) -> None:
        t = np.array([0, 1, 2, 6, 7, 11, 12], dtype=float)
        y = np.array([[1., 1., 1., 1.], [.1, .1, .1, .1], [.89, .7, .7, .95],
                      [.90, .8, .8, .95], [.88, .81, .7, .95], [.92, .90, .6, .95], [.93, .85, .6, .95]])
        result = voltage_recovery(t, y, ["1", "2", "3", "4"], [230, 101, 138, 100], 1.)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["first_return_after_clear_s"], 5.)
        self.assertEqual(result[0]["stays_above_through_trace_after_clear_s"], 10.)
        self.assertTrue(result[0]["first_by_5s"])
        self.assertFalse(result[1]["first_by_5s"])
        self.assertTrue(result[1]["first_by_10s"])
        self.assertIsNone(result[1]["stays_above_through_trace_after_clear_s"])
        self.assertIsNone(result[2]["first_return_after_clear_s"])

    def test_clearing_sample_and_short_horizon(self) -> None:
        t = np.array([0, 1, 2, 11], dtype=float)
        y = np.array([[1.0], [0.90], [0.5], [0.6]])
        self.assertFalse(voltage_recovery(t, y, ["a"], [230], 1)[0]["first_by_10s"])
        for bad in ([0, 1, 2, 10], [0, 1, 1, 11], [0, np.nan, 2, 11]):
            with self.subTest(times=bad), self.assertRaises(ValueError):
                voltage_recovery(bad, y, ["a"], [230], 1)

    def test_pole_counts_partition_the_zero_tolerance_band(self):
        tol = 1e-6
        values = np.array([-2*tol, -tol, -tol/2, 0., tol, 2*tol], dtype=complex)
        counts = count_poles(values, tol)
        self.assertEqual(counts, {"positive_real": 1, "zero_real": 4, "negative_real": 1})
        self.assertEqual(sum(counts.values()), len(values))

    def test_eigenfrequency_and_damping(self) -> None:
        z = complex(-0.5, 2 * np.pi)
        poles = np.array([0, -1, z, z.conjugate(), 0.2 + 2j * np.pi, -1 + 20j])
        result = modal_damping(poles)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0]["damped_hz"], 1.0)
        self.assertAlmostEqual(result[0]["damping_percent"], 50 / abs(z))
        self.assertTrue(result[0]["at_least_3_percent"])
        self.assertFalse(result[1]["at_least_3_percent"])
        with self.assertRaisesRegex(ValueError, "finite"):
            modal_damping(np.array([complex(np.nan, 2)]))


if __name__ == "__main__":
    unittest.main()
