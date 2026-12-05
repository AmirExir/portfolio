"""Check the portfolio one-line against an AC replay and known source terminals."""
from collections import Counter
import json
import unittest

from GNN.export_public_oneline import DESTINATION, build_example


class PublicOneLineTests(unittest.TestCase):
    def test_published_one_line_replays_opening_and_parallel_circuits(self) -> None:
        current = build_example()
        snapshot = json.loads(DESTINATION.read_text(encoding="utf-8"))
        self.assertTrue(snapshot.pop("generated_at_utc").endswith("+00:00"))
        self.assertEqual(snapshot, current)
        self.assertEqual(current["opened_row"], 1493)
        self.assertEqual(len(current["buses"]), 6)
        branches = current["branches"]
        self.assertEqual({c["row"] for c in branches}, {891, 1285, 1493, 1494, 1495, 1496, 1497})
        open_ends = [(c["from_bus"], c["to_bus"]) for c in branches if not c["in_service"]]
        self.assertEqual(open_ends, [(5375, 5346)])
        circuits = Counter(tuple(sorted((c["from_bus"], c["to_bus"]))) for c in branches)
        self.assertEqual(circuits[(5346, 5441)], 2)
        self.assertEqual(circuits[(5346, 5443)], 2)
        buses = {b["id"]: b for b in current["buses"]}
        self.assertAlmostEqual(buses[5346]["verified_voltage_pu"], 1.017075, places=5)
        self.assertAlmostEqual(buses[5375]["verified_voltage_pu"], 0.996575, places=5)
