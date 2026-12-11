"""Independent AC comparisons and sampling boundaries for the hourly Texas voltage audit."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from GNN.aeg_case import load_demo
from GNN.aeg_interconnection import solve_interconnection_snapshot
from GNN.aeg_interconnection_audit import audit_voltage_timeline
from GNN.aeg_interconnection_texas import reference_voltage_flags
from GNN.aeg_interconnection_timeline import screen_voltage_timeline
from GNN.aeg_workspace import Workspace


OUTAGE = "branch:1"
SOLVE = "GNN.aeg_interconnection_audit.solve_interconnection_snapshot"
COUNTS = ("detected", "false_alerts", "missed", "in_range")


def counts(predicted: set[int], actual: set[int], monitored: set[int]) -> dict[str, int]:
    """Count decisions by source bus without relying on AEGLab's metric functions."""
    return dict(detected=len(predicted & actual), false_alerts=len(predicted - actual),
                missed=len(actual - predicted), in_range=len(monitored - predicted - actual))


class TimelineAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case = load_demo("activsg2000")
        cls.profile = [dict(hour=h, background_factor=1.0, project_fraction=h / 4) for h in range(1, 5)]
        cls.screen = screen_voltage_timeline(
            Workspace(cls.case), bus_id=2132, peak_mw=24., power_factor=.95,
            profile=cls.profile, outages=[OUTAGE], device="cpu")

    def test_sampled_hour_agrees_with_independent_ac_and_intact_prior(self) -> None:
        ws = Workspace(self.case)
        progress = []
        result = audit_voltage_timeline(ws, self.screen, sample_hours=1, seed=72,
                                        progress=lambda done, total, label: progress.append((done, total)))
        rows = result["rows"]
        self.assertEqual(len({row["hour"] for row in rows}), 1)
        self.assertEqual({row["outage"] for row in rows}, {None, OUTAGE})
        self.assertEqual(progress[-1], (2, 2))
        monitored = set(self.case.buses.loc[self.case.buses.nominal_kv.gt(100), "bus_id"])
        self.assertEqual(len(monitored), 1551)
        by_topology = {item["outage"]: item for item in result["by_topology"]}
        summed = Counter()
        prior_summed = Counter()
        for row in rows:
            hour, outage = row["hour"], row["outage"]
            with self.subTest(hour=hour, outage=outage):
                self.assertEqual(row["status"], "accepted", row["reason"])
                ac = solve_interconnection_snapshot(
                    ws, bus_id=2132, requested_mw=24. * self.profile[hour - 1]["project_fraction"],
                    background_factor=1., power_factor=.95, outage=outage)
                self.assertEqual(ac["status"], "converged")
                low = .90 if outage else .95
                flags = {bus["bus_id"] for bus in ac["buses"] if bus["bus_id"] in monitored
                         and (bus["vm_pu"] < low - 1e-8 or bus["vm_pu"] > 1.05 + 1e-8)}
                voltages = self.case.net.res_bus.vm_pu
                prior = monitored.intersection(voltages[(voltages < low - 1e-8) | (voltages > 1.05 + 1e-8)].index)
                screen_row = next(item for item in self.screen["rows"]
                                  if item["hour"] == hour and item["outage"] == outage)
                predicted = set(self.screen["alert_bus_sets"][screen_row["alert_set"]])
                self.assertEqual(set(row["missed_bus_ids"]), flags - predicted)
                self.assertEqual(set(row["false_alert_bus_ids"]), predicted - flags)
                expected = counts(predicted, flags, monitored)
                baseline = counts(prior, flags, monitored)
                for key in COUNTS:
                    self.assertEqual(row[key], expected[key])
                    self.assertEqual(by_topology[outage][key], expected[key])
                    self.assertEqual(by_topology[outage]["intact_prior"][key], baseline[key])
                summed.update(expected)
                prior_summed.update(baseline)
        summary = result["summary"]
        for key in COUNTS:
            self.assertEqual(summary[key], summed[key])
            self.assertEqual(summary["intact_prior"][key], prior_summed[key])
        self.assertEqual((summary["attempted_states"], summary["accepted_states"], summary["rejected_states"]),
                         (2, 2, 0))
        self.assertEqual(summary["assessed_bus_states"], 2 * len(monitored))
        self.assertAlmostEqual(summary["precision"], summed["detected"] / (summed["detected"] + summed["false_alerts"]))
        self.assertAlmostEqual(summary["recall"], summed["detected"] / (summed["detected"] + summed["missed"]))
        self.assertAlmostEqual(summary["violation_f1"], 2 * summed["detected"] /
                               (2 * summed["detected"] + summed["missed"] + summed["false_alerts"]))
        json.dumps(result, allow_nan=False)

    def test_uniform_sample_retains_every_topology_even_on_ac_failure(self) -> None:
        ws = Workspace(self.case)

        def mixed_reference(ws: Workspace, **kwargs: object) -> dict:
            reference = solve_interconnection_snapshot(ws, **kwargs)
            if kwargs["outage"]:
                reference.update(status="partial supply", diagnostics=["Synthetic outage island"])
            return reference

        with patch(SOLVE, side_effect=mixed_reference) as solve:
            result = audit_voltage_timeline(ws, self.screen, sample_hours=2, seed=42)
        self.assertEqual(solve.call_count, 4)
        summary = result["summary"]
        self.assertEqual((summary["attempted_states"], summary["accepted_states"], summary["rejected_states"]),
                         (4, 2, 2))
        hours = {r["hour"] for r in result["rows"]}
        self.assertEqual(len(hours), 2)
        self.assertEqual({(r["hour"], r["outage"]) for r in result["rows"]},
                         {(hour, state) for hour in hours for state in (None, OUTAGE)})
        rejected = [r for r in result["rows"] if r["status"] == "rejected"]
        self.assertEqual({r["outage"] for r in rejected}, {OUTAGE})
        self.assertTrue(all(r["reason"] for r in rejected))
        self.assertEqual(summary["assessed_bus_states"], 2 * 1551)
        empty = next(r for r in result["by_topology"] if r["outage"] == OUTAGE)
        for key in COUNTS:
            self.assertEqual(empty[key], 0)
        for key in ("precision", "recall", "violation_f1"):
            self.assertIsNone(empty[key])
        with patch(SOLVE, side_effect=mixed_reference):
            repeated = audit_voltage_timeline(ws, self.screen, sample_hours=2, seed=42)
        self.assertEqual([r["hour"] for r in result["rows"]], [r["hour"] for r in repeated["rows"]])

    def test_zero_alert_sample_still_verifies_and_undefined_metrics_are_null(self) -> None:
        ws = Workspace(self.case)
        screen = deepcopy(self.screen)
        screen["alert_bus_sets"] = [[]]
        for row in screen["rows"]:
            row.update(alert_set=0, alert_buses=0)
        screen["summary"]["states_with_alerts"] = 0

        monitored_id = int(self.case.buses.loc[self.case.buses.nominal_kv.gt(100), "bus_id"].iloc[0])

        def reference_with_outage_miss(ws: Workspace, **kwargs: object) -> dict:
            reference = solve_interconnection_snapshot(ws, **kwargs)
            for bus in reference["buses"]:
                if kwargs["outage"] and bus["bus_id"] == monitored_id:
                    bus.update(voltage_status="Low", vm_pu=.88)
                else:
                    bus.update(voltage_status="In range", vm_pu=1.0)
            return reference

        with patch(SOLVE, side_effect=reference_with_outage_miss):
            result = audit_voltage_timeline(ws, screen, sample_hours=1, seed=42)
        summary = result["summary"]
        self.assertEqual((summary["accepted_states"], summary["in_range"]), (2, 2 * 1551 - 1))
        self.assertEqual([summary[k] for k in ("detected", "false_alerts", "missed")], [0, 0, 1])
        self.assertEqual([summary[k] for k in ("precision", "recall", "violation_f1")], [None, 0., 0.])
        intact = next(row for row in result["by_topology"] if row["outage"] is None)
        self.assertEqual([intact[k] for k in ("precision", "recall", "violation_f1")], [None, None, None])
        outage = next(row for row in result["rows"] if row["outage"] == OUTAGE)
        self.assertEqual(outage["missed_bus_ids"], [monitored_id])
        json.dumps(result, allow_nan=False)

    def test_unavailable_external_grid_balance_or_capability_cannot_qualify_a_reference(self) -> None:
        ws = Workspace(self.case)
        reference = solve_interconnection_snapshot(ws, bus_id=2132, requested_mw=6., power_factor=.95,
                                                  background_factor=1.)
        self.assertEqual((reference["status"], reference["source_limit_violations"]), ("converged", []))
        readings = reference["reference_sources"]
        self.assertEqual(len(readings), 1)
        for field, bad in (("p_mw", None), ("q_mvar", float("nan")), ("max_q_mvar", float("inf"))):
            broken = {**reference, "reference_sources": [dict(readings[0], **{field: bad})]}
            with self.subTest(field=field), self.assertRaises(ValueError):
                reference_voltage_flags(broken, self.case.net.bus.vn_kv, 0.)

    def test_stale_case_or_criteria_and_invalid_sampling_fail_before_solving(self) -> None:
        ws = Workspace(self.case)
        with patch(SOLVE) as solve:
            for sample_hours in (True, 0, 5, 1.5):
                with self.subTest(sample_hours=sample_hours), self.assertRaises(ValueError):
                    audit_voltage_timeline(ws, self.screen, sample_hours=sample_hours, seed=12)
            for seed in (True, -1, 1.5):
                with self.subTest(seed=seed), self.assertRaises(ValueError):
                    audit_voltage_timeline(ws, self.screen, sample_hours=1, seed=seed)
            ws.set_limits(replace(ws.limits, min_kv_exclusive=230.))
            with self.assertRaises(ValueError):
                audit_voltage_timeline(ws, self.screen, sample_hours=1, seed=12)
            ws = Workspace(self.case)
            ws.set_service(OUTAGE, False)
            with self.assertRaises(ValueError):
                audit_voltage_timeline(ws, self.screen, sample_hours=1, seed=12)
            solve.assert_not_called()

    def test_inconsistent_recorded_decisions_fail_before_ac(self) -> None:
        screen = self.screen
        first, *rest = screen["rows"]
        missing = dict(screen, rows=rest)
        duplicate = dict(screen, rows=[first, first, *rest])
        wrong_demand = dict(screen, rows=[dict(first, requested_mw=999.), *rest])
        out_of_scope = dict(screen, alert_bus_sets=[*screen["alert_bus_sets"], [-1]],
                            rows=[dict(first, alert_buses=1, alert_set=len(screen["alert_bus_sets"])), *rest])
        with patch(SOLVE) as solve:
            for label, altered in (("missing", missing), ("duplicate", duplicate),
                                   ("demand", wrong_demand), ("scope", out_of_scope)):
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, label):
                    audit_voltage_timeline(Workspace(self.case), altered, sample_hours=len(self.profile), seed=0)
            solve.assert_not_called()
