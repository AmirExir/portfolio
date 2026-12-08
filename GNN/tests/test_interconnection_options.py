"""Profile, mitigation and independent numerical checks for an interconnection request."""
import csv
from dataclasses import replace
import io
import json
import unittest

from GNN.aeg_case import load_demo
from GNN.aeg_interconnection import run_interconnection
from GNN.aeg_interconnection_io import (
    MAX_HOURS, demo_profile, read_profile_csv, report_csv, scenario_costs, storage_requirement, validate_profile,
)
from GNN.aeg_interconnection_options import feeder_crosscheck, run_uprate, upratable_branches
from GNN.aeg_workspace import Workspace


class ProfileTests(unittest.TestCase):
    def test_csv_and_leap_year_boundaries(self) -> None:
        header = b"hour,background_factor,project_fraction\r\n"
        payload = b"\xef\xbb\xbf" + header + b"1,1.25,0\r\n2,0,1\r\n"
        self.assertEqual(read_profile_csv(payload)[1], dict(hour=2, background_factor=0, project_fraction=1))
        for bad in (b"0,0,0", b"1,-1,.1", b"1,inf,0", b"1,0,1.1", b"1,nan,0", b"1,2,0,3",
                    b"1,1", b"1,1,0\n3,1,0"):
            with self.subTest(data=bad), self.assertRaises(ValueError):
                read_profile_csv(header + bad)
        with self.assertRaises(ValueError):
            read_profile_csv(b"hour,background_factor,background_factor\n1,2,3")
        full = [dict(hour=i + 1, background_factor=1., project_fraction=.8) for i in range(MAX_HOURS)]
        self.assertEqual(len(validate_profile(full)), 8784)
        with self.assertRaises(ValueError):
            validate_profile(full + [dict(full[-1], hour=8785)])

    def test_storage_and_horizon_costs_use_common_schedule(self) -> None:
        report = dict(schedule=[{"curtailment_mw": 4.0}, {"curtailment_mw": 2.0}],
                      metadata={"power_factor": 0.8, "started_utc": "source"})
        storage = storage_requirement(report)
        self.assertEqual([storage[k] for k in ("peak_mw", "peak_mva", "energy_mwh")], [4, 5, 6])
        self.assertIsNone(scenario_costs(report)[0]["modeled_horizon_total_usd"])
        mitigation = dict(schedule=[{"curtailment_mw": 1.0}, {"curtailment_mw": 0.0}],
                          metadata={"power_factor": .8, "parent_study_started_utc": "source",
                                    "rating_sensitivity": {}})
        costs = scenario_costs(report, flex_usd_per_mwh=80, storage_installed_usd=2500,
                               stored_energy_usd_per_mwh=20, upgrade_report=mitigation, upgrade_installed_usd=4000)
        self.assertEqual([r["modeled_horizon_total_usd"] for r in costs], [480, 2620, 4080])
        report["schedule"][0]["curtailment_mw"] = None
        self.assertIsNone(storage_requirement(report)["energy_mwh"])
        self.assertTrue(all(r["modeled_horizon_total_usd"] is None for r in scenario_costs(report)))
        with self.assertRaises(ValueError):
            scenario_costs(report, flex_usd_per_mwh=-1)
        with self.assertRaises(ValueError):
            scenario_costs(report, upgrade_report=report)


class InterconnectionOptionTests(unittest.TestCase):
    def test_independent_rating_change_and_hourly_export(self) -> None:
        ws = Workspace(load_demo("raw3"))
        branch = "transformer:205:330:T1"
        profile = [dict(demo_profile()[3], hour=1)]
        kwargs = dict(bus_id=330, peak_mw=40., power_factor=.95, profile=profile, outages=[])
        report = run_interconnection(ws, **kwargs)
        self.assertIn(branch, upratable_branches(ws))
        alternative = run_uprate(ws, report, branch, 50.)
        self.assertAlmostEqual(alternative["rows"][0]["peak_loading_percent"],
                               report["rows"][0]["peak_loading_percent"] / 1.5)
        self.assertGreater(alternative["schedule"][0]["verified_served_mw"],
                           report["schedule"][0]["verified_served_mw"])
        self.assertEqual(ws.case.branches.set_index("branch_id").at[branch, "rating_mva"], 75)
        row = next(csv.DictReader(io.StringIO(report_csv(alternative).decode())))
        meta = json.loads(row["study_metadata_json"])
        self.assertEqual(meta["rating_sensitivity"]["rating_changes"]["rating_mva"]["assumed_mva"], 112.5)
        self.assertEqual(row["source_sha256"], ws.case.source_sha256)
        self.assertEqual(float(row["common_served_mw"]), alternative["schedule"][0]["verified_served_mw"])
        ws.set_limits(replace(ws.limits, thermal_percent=99.))
        with self.assertRaisesRegex(ValueError, "changed"):
            run_uprate(ws, report, branch, 10.)

    def test_intact_gnn_comparison_at_new_load_bus(self) -> None:
        from GNN.gnn_device import available_devices

        ws = Workspace(load_demo("cigre_mv"))
        report = run_interconnection(ws, bus_id=3, peak_mw=.4, power_factor=.95,
                                     profile=[dict(hour=1, background_factor=.9, project_fraction=.5)], outages=[])
        reference = feeder_crosscheck(ws, report, 1, "cpu")
        self.assertEqual(reference["runtime"]["device"], "cpu")
        self.assertEqual(reference["requested_mw"], .2)
        self.assertEqual(reference["targets"]["voltage"]["assessed"], 15)
        self.assertEqual(reference["targets"]["thermal"]["assessed"], 14)
        for target, item in reference["targets"].items():
            self.assertGreaterEqual(item["mae"], 0)
            self.assertEqual(item["assessed"], sum(item[k] for k in ("detected", "missed", "false_alerts", "in_range")))
            self.assertTrue(item["checkpoint_sha256"])
        for backend in available_devices().keys() - {"cpu"}:
            accelerated = feeder_crosscheck(ws, report, 1, backend)
            for target in reference["targets"]:
                self.assertAlmostEqual(accelerated["targets"][target]["mae"], reference["targets"][target]["mae"],
                                       delta=5e-5)


if __name__ == "__main__":
    unittest.main()
