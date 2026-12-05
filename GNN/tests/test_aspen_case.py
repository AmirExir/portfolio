"""ASPEN OLX topology contracts and native exporter control flow."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import pandas as pd

from GNN.aspen_case import inspect_olx
from GNN.export_aspen_olr import export_olr


SAMPLE = Path(__file__).resolve().parents[1] / "demo" / "formats" / "aspen_sample.olx"
CONTENT = SAMPLE.read_bytes()


class AspenCaseTests(TestCase):
    def test_numberless_buses_parallel_circuits_switch_and_mixed_rating_units(self) -> None:
        case = inspect_olx(CONTENT)
        self.assertEqual(case.version, "15.4")
        self.assertEqual(case.base_mva, 100)
        self.assertEqual(case.source_sha256, sha256(CONTENT).hexdigest())
        self.assertEqual(case.inventory_only, {"LOAD": 1})
        self.assertEqual(case.buses.bus_number.tolist(), [101, 102, 0, 0])
        self.assertEqual(case.buses.bus_id.nunique(), 4)
        self.assertTrue(case.buses.stored_voltage_pu.isna().all())
        lines = case.branches.query("kind == 'LINE'")
        self.assertEqual(lines.circuit_id.tolist(), ["A", "B"])
        self.assertEqual(lines.status.tolist(), ["In service", "Out of service"])
        self.assertEqual(lines.from_bus.nunique(), 1)
        self.assertEqual(lines.to_bus.nunique(), 1)
        self.assertEqual(lines.branch_id.nunique(), 2)
        self.assertEqual(lines.rating_a.tolist(), [420, 390])
        self.assertTrue(lines.rating_mva.isna().all())
        self.assertEqual(case.branches.iloc[2].rating_mva, 40)
        self.assertEqual(case.branches.iloc[3].status, "Open")
        self.assertEqual(case.branches.iloc[3].rating_a, 600)

    def test_missing_attributes_preserve_unknown_and_stored_phasor_is_labeled(self) -> None:
        root = ET.fromstring(CONTENT)
        first_bus = root.find("OLXDBTABLE[@NAME='BUS']")[0]
        ET.SubElement(first_bus, "DATAFIELD", NAME="BS_VR", VALUE="0.6")
        ET.SubElement(first_bus, "DATAFIELD", NAME="BS_VI", VALUE="0.8")
        first_line = root.find("OLXDBTABLE[@NAME='LINE']")[0]
        first_line.remove(first_line.find("DATAFIELD[@NAME='LN_FLAG']"))
        first_line.remove(first_line.find("DATAFIELD[@NAME='LN_RATG1']"))
        case = inspect_olx(ET.tostring(root))
        self.assertEqual(case.buses.iloc[0].stored_voltage_pu, 1)
        self.assertAlmostEqual(case.buses.iloc[0].stored_angle_deg, 53.1301023542)
        self.assertEqual(case.branches.iloc[0].status, "Unknown")
        self.assertTrue(pd.isna(case.branches.iloc[0].rating_a))

    def test_source_identifiers_dates_and_record_counts(self) -> None:
        for query, field, value, message in [
            ("BUS", "BS_NO", "102", "identit|Duplicate"),
            ("LINE", "TERMGUID1", "{00000000-0000-0000-0000-000000000095}", "outside"),
            ("LINE", "TERMBNO1", "435", "identities disagree"),
            ("LINE", "LN_CID", "Z", "Conflicting"),
            ("LINE", "LN_RATG1", "nan", "Non-finite"),
            ("SWITCH", "SW_STAT", "3", "switch position"),
        ]:
            with self.subTest(field=field):
                root = ET.fromstring(CONTENT)
                record = root.find(f"OLXDBTABLE[@NAME='{query}']")[0]
                next(e for e in record.iter() if e.get("NAME") == field).set("VALUE", value)
                with self.assertRaisesRegex(ValueError, message):
                    inspect_olx(ET.tostring(root))
        for corrupt in [
            CONTENT.replace(b'RECCOUNT="4"', b'RECCOUNT="3"', 1),
            CONTENT.replace(b'COUNT="9"', b'COUNT="20"', 1),
            CONTENT.replace(b'LOAD="1"', b'XFMR3="1"', 1),
            CONTENT.replace(b'OLRVERSION="15.4"', b'OLRVERSION="16.0"', 1),
        ]:
            with self.assertRaises(ValueError):
                inspect_olx(corrupt)

    def test_partial_or_unsafe_inputs_fail_closed(self) -> None:
        for invalid in [b"", b"not XML", b"<ASPENOLX><OLXDIFF/></ASPENOLX>", b"<ASPENOLXDB",
                        b'<!DOCTYPE r [<!ENTITY payload "XX">]><ASPENOLXDB>&payload;</ASPENOLXDB>']:
            with self.subTest(invalid=invalid[:15]), self.assertRaises(ValueError):
                inspect_olx(invalid)


class NativeExportTests(TestCase):
    def test_vendor_export_read_only_noclobber_and_round_trip(self) -> None:
        api = Mock(OLXAPI_FAILURE=0, OLXAPI_OK=1)
        api.LoadDataFile.return_value = api.CloseDataFile.return_value = 1

        def run(command: str) -> int:
            root = ET.fromstring(command)
            self.assertEqual((root.tag, root.get("FORMAT"), root.get("DATATYPE"), root.get("SCOPE")),
                             ("EXPORTNETWORK", "XML", "3", "0"))
            Path(root.attrib["OUTPUTPATHNAME"]).write_bytes(CONTENT)
            return 1

        api.Run1LPFCommand.side_effect = run
        with TemporaryDirectory() as folder:
            source, destination = Path(folder, "demo.olr"), Path(folder, "demo.olx")
            source.write_bytes(b"API adapter test stand-in")
            export_olr(api, source, destination)
            api.LoadDataFile.assert_called_once_with(str(source.resolve()), 1, prt=False)
            api.CloseDataFile.assert_called_once_with()
            self.assertEqual(len(inspect_olx(destination.read_bytes()).buses), 4)
            with self.assertRaises(FileExistsError):
                export_olr(api, source, destination)
            self.assertEqual(source.read_bytes(), b"API adapter test stand-in")

    def test_vendor_errors_publish_no_output(self) -> None:
        for load, export, close in [(0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 1, 1), (1, 1, 0)]:
            with self.subTest(load=load, export=export, close=close), TemporaryDirectory() as folder:
                api = Mock(OLXAPI_FAILURE=0, OLXAPI_OK=1)
                api.LoadDataFile.return_value = load
                api.Run1LPFCommand.return_value = export
                api.CloseDataFile.return_value = close
                source, destination = Path(folder, "demo.olr"), Path(folder, "demo.olx")
                source.touch()
                with self.assertRaises(RuntimeError):
                    export_olr(api, source, destination)
                self.assertFalse(destination.exists())
                self.assertEqual(list(Path(folder).iterdir()), [source])
                if load:
                    api.CloseDataFile.assert_called_once()
