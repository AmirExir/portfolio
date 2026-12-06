"""Independent circuit, numerical refinement, signed-current and input coverage for linear EMT."""
from dataclasses import replace
from hashlib import sha256
import unittest

import numpy as np

from GNN.aeg_rlc import DEMO, demo_reference, read_netlist, run_transient


class TransientTests(unittest.TestCase):
    def test_finite_ramp_series_rlc_matches_closed_form_and_refines(self) -> None:
        circuit = read_netlist(DEMO.read_bytes())
        meta, frame = run_transient(circuit)
        ref = demo_reference(frame)
        self.assertEqual(meta["source_sha256"], sha256(DEMO.read_bytes()).hexdigest())
        self.assertEqual(len(frame), 2001)
        self.assertEqual(meta["source_breakpoints_s"], [0.0005, 0.00055])
        self.assertAlmostEqual(meta["actual_max_step_s"], 5e-6)
        self.assertLess(meta["max_abs_kcl_residual_a"], 1e-8)
        self.assertLess(meta["energy_balance"]["max_balance_error_j"], 2e-9)
        self.assertLess(ref["max_voltage_error_v"], 0.121)
        self.assertLess(ref["max_current_error_a"], 0.0039)
        self.assertAlmostEqual(frame["V(bank) [V]"].max(), ref["peak_capacitor_voltage_v"], delta=.15)
        np.testing.assert_allclose(frame["I(R1) [A]"], frame["I(C1) [A]"], atol=1e-8)
        np.testing.assert_allclose(-frame["I(V1) [A]"], frame["I(L1) [A]"], atol=1e-8)
        finer_meta, finer_frame = run_transient(replace(circuit, timestep_s=circuit.timestep_s / 2))
        fine_ref = demo_reference(finer_frame)
        self.assertLess(fine_ref["max_voltage_error_v"], ref["max_voltage_error_v"]/3.9)
        self.assertLess(finer_meta["max_timestep_difference_a"], meta["max_timestep_difference_a"]/3.9)

    def test_nonzero_initialization_dc_and_current_source_polarity(self) -> None:
        sample = b"""Resistor and capacitor with a current source
Ifeed 0 Load DC 2m
Rload load 0 2k
Csh LOAD 0 5u
.tran 1u 5u
.end"""
        circuit = read_netlist(sample)
        self.assertEqual(circuit.nodes, ("Load",))
        _, frame = run_transient(circuit)
        np.testing.assert_allclose(frame["V(Load) [V]"], 4)
        np.testing.assert_allclose(frame["I(Rload) [A]"], 2e-3)
        np.testing.assert_allclose(frame["I(Csh) [A]"], 0., atol=1e-11)

    def test_step_on_non_grid_boundary_and_dimensioned_si_suffix(self) -> None:
        sample = b"""Nonuniform grid and parallel resistor
V1 a 0 PWL(0,0 1.13u,0 1.33u,3.0)
R1 a 0 2MEG
R2 a 0 2M
.tran 1u 3u
.end"""
        meta, frame = run_transient(read_netlist(sample))
        np.testing.assert_allclose(meta["source_breakpoints_s"], [1.13e-6, 1.33e-6], rtol=1e-15)
        self.assertTrue(all((frame.time_s == t).any() for t in meta["source_breakpoints_s"]))
        self.assertAlmostEqual(frame["I(R1) [A]"].iloc[-1], 1.5e-6)
        self.assertAlmostEqual(frame["I(R2) [A]"].iloc[-1], 1500.)

    def test_sinusoidal_rl_energization_matches_analytical_solution(self) -> None:
        sample = b"""Sinusoidal feeder equivalent
V1 source 0 SIN(0 100 60)
R1 source mid 10
L1 mid 0 50m
.tran 10u 20m
.end"""
        meta, frame = run_transient(read_netlist(sample))
        omega = 2*np.pi*60
        phi = np.arctan2(omega * .05, 10)
        t = frame.time_s.to_numpy()
        expected = 100 / np.hypot(10, omega*.05) * (np.sin(omega*t - phi) + np.sin(phi)*np.exp(-200*t))
        np.testing.assert_allclose(frame["I(L1) [A]"], expected, atol=8e-6)
        self.assertLess(meta["max_abs_kcl_residual_a"], 1e-8)

    def test_source_constrained_energy_storage_tracks_slope_without_artificial_ringing(self) -> None:
        # At a PWL corner the reported value is the incoming (left-limit) current/voltage.
        for source, element, channel, expected in [
            ("V1 a 0", "C1 a 0 2u", "I(C1) [A]", 0.004),
            ("I1 0 a", "L1 a 0 2m", "V(a) [V]", 4.0)
        ]:
            text = f"Piecewise-linear direct drive\n{source} PWL(0 0 1m 0 2m 2)\n{element}\n.tran 10u 3m\n.end"
            m, f = run_transient(read_netlist(text.encode()))
            self.assertIn("BDF2", m["integration_method"])
            exact = np.where((f.time_s > .001) & (f.time_s <= .002), expected, 0.)
            np.testing.assert_allclose(f[channel], exact, atol=1e-10)

    def test_invalid_netlists_fail_before_solve(self) -> None:
        unsupported = [b".include custom.lib", b".control", b"E1 ctrl 0 out 0 10",
                       b"D1 out 0 diode", b"L1 n 0 0", b"r1 n 0 1", b"Rbad n n 1",
                       b"C1 n 0 1e500", b"V1 n 0 PWL(0 0 0 2)", b"I1 n 0 SIN(1 1 -10)",
                       b".tran 1e-9 100"]
        for record in unsupported:
            with self.subTest(record=record), self.assertRaises(ValueError):
                read_netlist(b"Validation fixture\nR1 n 0 1\n"+record+b"\n.tran .1 1\n.end")
        for data in [b"R1 n 0 1\nV1 n 0 2\n.tran .1 1\n.end", b"Title\nR1 n 0 2\n.tran .1 1",
                     b"Title\nR1 a b 2\n.tran .1 1\n.end", b"a" * (129*1024)]:
            with self.assertRaises(ValueError):
                read_netlist(data)

    def test_singular_dc_and_aliased_source_report_failed_run(self) -> None:
        for sample, message in [
            (b"Floating source side\nR1 a b 1\nR2 c 0 1\n.tran .1 1\n.end", "unique DC"),
            (b"Conflict\nV1 a 0 1\nV2 a 0 2\nR1 a 0 10\n.tran .01 1\n.end", "unique DC"),
            (b"Aliased\nV1 a 0 SIN(0 5 1000)\nR1 a 0 10\n.tran .01 1\n.end", "resolve")]:
            with self.assertRaisesRegex(ValueError, message):
                run_transient(read_netlist(sample))
