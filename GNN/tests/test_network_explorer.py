"""Verify that public drawings preserve source identity, connectivity, status and coordinate provenance."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from GNN.activs_geography import DEMO_CASE
from GNN.activs_source import load_activs, sample_group
from GNN.network_explorer import load_network, neighborhood
from GNN.public_feeder import load_public_feeder


class TransmissionExplorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_network("activsg2000", source_case=DEMO_CASE, opened_branch_row=1493)

    def test_all_source_rows_and_station_joins(self) -> None:
        buses, branches = self.model.buses, self.model.branches
        self.assertEqual((len(buses), buses.station_id.nunique(), len(branches)), (2000, 1250, 3206))
        self.assertTrue(buses.bus_id.is_unique and branches.branch_id.is_unique)
        self.assertEqual(len(buses[["x", "y"]].drop_duplicates()), 2000)
        self.assertEqual(branches.source_row.tolist(), list(range(1, 3207)))
        self.assertEqual(branches.kind.value_counts().to_dict(), {"Line": 2345, "Transformer": 861})
        self.assertEqual(branches.solver_element.value_counts().to_dict(), {"line": 2359, "impedance": 847})
        self.assertEqual(buses.groupby("station_id")[["lon", "lat"]].nunique().max().max(), 1)
        bus = buses.set_index("bus_id").loc[1001]
        self.assertEqual((bus["name"], bus.nominal_kv, bus.station_id, bus.lat, bus.lon),
                         ("ODESSA 2 0", 115, 1, 31.906736, -102.262348))

    def test_model_matches_converted_solver_input_and_sampled_outage(self) -> None:
        base, source = load_activs(DEMO_CASE)
        net, _, sample = sample_group(base, source, 12345, 0)
        opened = int(net.line.at[sample, "source_branch_row"]) + 1
        self.assertEqual(opened, 1493)
        branches = self.model.branches.set_index("source_row")
        for kind in ("line", "impedance"):
            table = net[kind]
            represented = branches.loc[table.source_branch_row.to_numpy(dtype=int) + 1]
            np.testing.assert_array_equal(represented.from_bus, table.from_bus)
            np.testing.assert_array_equal(represented.to_bus, table.to_bus)
            np.testing.assert_array_equal(represented.rating_mva, table.source_rate_a_mva)
            self.assertTrue(represented.solver_element.eq(kind).all())
        failed = branches[~branches.in_service]
        self.assertEqual(failed.index.tolist(), [opened])
        self.assertEqual((int(failed.from_bus.iloc[0]), int(failed.to_bus.iloc[0]), failed.status.iloc[0]),
                         (5375, 5346, "Sampled open"))
        self.assertTrue(base.line.in_service.all())
        self.assertTrue(load_network("activsg2000").branches.in_service.all())

    def test_neighborhood_retains_open_and_parallel_circuits(self) -> None:
        local = neighborhood(self.model, 5375, hops=1)
        self.assertEqual(set(local.buses.bus_id), {5375, 5346, 5026, 5199})
        self.assertIn("branch:1493", local.branches.branch_id.to_list())
        pairs = self.model.branches.groupby(["from_bus", "to_bus"]).size()
        (a, b) = pairs[pairs > 1].index[0]
        local = neighborhood(self.model, a, hops=1)
        self.assertEqual(len(local.branches.query("from_bus == @a and to_bus == @b")), pairs.loc[(a, b)])
        large = neighborhood(self.model, 5375, hops=8, max_buses=12)
        self.assertEqual(len(large.buses), 12)
        self.assertGreater(large.eligible_bus_count, 12)
        self.assertTrue(nx.is_connected(nx.from_pandas_edgelist(large.branches, "from_bus", "to_bus")))
        pd.testing.assert_frame_equal(large.buses, neighborhood(self.model, 5375, 8, 12).buses)
        self.assertEqual(neighborhood(self.model, 5375, 0).buses.bus_id.to_list(), [5375])

    def test_invalid_source_or_scope_fails(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "case.m"
            source.write_text("function mpc = incomplete")
            with self.assertRaisesRegex(ValueError, "pinned MATPOWER"):
                load_network("activsg2000", source_case=source)
        cross_voltage = self.model.branches.query('solver_element == "impedance"').iloc[0].source_row
        for opening in (0, cross_voltage, 99999, True):
            with self.subTest(opening=opening), self.assertRaisesRegex(ValueError, "solver line"):
                load_network("activsg2000", opened_branch_row=opening)
        for args in ((-1, 1, 20), (1001, -1, 20), (1001, 1, 0), (1001, 1, 1000)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                neighborhood(self.model, *args)


class FeederExplorerTests(unittest.TestCase):
    def test_switches_ratings_and_geography_match_scored_networks(self) -> None:
        for case, bus_count, active_count, open_count in (
                ("mv_oberrhein", 320, 318, 6), ("mv_oberrhein_mv", 179, 177, 6), ("cigre_mv", 15, 14, 3)):
            with self.subTest(case=case):
                model = load_network(case)
                feeder = load_public_feeder(case)
                self.assertEqual(len(model.buses), bus_count)
                self.assertEqual(len(model.buses[["x", "y"]].drop_duplicates()), bus_count)
                self.assertEqual(len(model.switches), len(feeder.net.switch))
                self.assertEqual(model.switches.switch_id.nunique(), len(feeder.net.switch))
                active = model.branches[model.branches.in_service].set_index("branch_id")
                opened = model.branches.query('status == "Open switch"')
                self.assertEqual((len(active), len(opened)), (active_count, open_count))
                self.assertEqual(set(opened.branch_id), set(model.switches.loc[~model.switches.closed, "branch_id"]))
                source_ids = feeder.entity_ids["thermal"]
                np.testing.assert_allclose(active.loc[source_ids, "rating_mva"], feeder.grid.capacity)
                np.testing.assert_equal(active.loc[source_ids, "from_bus"].to_numpy(),
                                        feeder.grid.bus_ids[feeder.grid.start].to_numpy())
                np.testing.assert_equal(active.loc[source_ids, "to_bus"].to_numpy(),
                                        feeder.grid.bus_ids[feeder.grid.end].to_numpy())
                if case == "cigre_mv":
                    self.assertTrue(model.buses[["lat", "lon"]].isna().all().all())
                    continue
                self.assertTrue(model.buses[["lat", "lon"]].notna().all().all())
                first = model.buses.set_index("bus_id").loc[0]
                # Independent EPSG:31467 -> EPSG:4326 projection of the earlier case's source point.
                np.testing.assert_allclose([first.lon, first.lat], [7.765225672614365, 48.41091584192147], atol=1e-12, rtol=0)
                lines = model.branches[model.branches.solver_element == "line"]
                self.assertEqual(lines.route_lonlat.notna().sum(), 180)
                self.assertEqual(lines.loc[lines.route_lonlat.isna(), "branch_id"].tolist(), ["line:165"])
                self.assertTrue((lines.rating_ka > 0).all())
