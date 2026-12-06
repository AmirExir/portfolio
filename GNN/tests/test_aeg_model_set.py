"""Case association, immutable source identity and contract tests for native workers."""
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from GNN.aeg_emt import matching_project_catalog
from GNN.aeg_dynamic_case import validate_dyr
from GNN.aeg_model_set import checked_files, dll_machine, dyr_inventory, open_model_set
from GNN.aeg_open_study import open_study
from GNN.aeg_pscad_file import open_project
from GNN.aeg_psse_native import load_installed
from GNN.aeg_workspace import Workspace
from GNN.tests.test_aeg_pscad_file import SOURCE
from psse_validate_case import PSSEError

RAW = (Path(__file__).resolve().parents[1] / "demo/psse/three_bus.raw").read_bytes()
DYR = b"101 'GENCLS' 1 5 0 /\n101, 'USRMDL', '2', 'CustomMachine'  1 2 /"
PSWX = b"""<workspace><projects><project name="TestPlant" type="project" filepath="folder/TestPlant.pscx"/>
<project name="Controls" type="library" filepath="Controls.pslx"/></projects>
<simulations><simulation name="Summer"/></simulations></workspace>"""


def inert_header() -> bytes:
    """Return just a PE file header without code or any loadable sections."""
    buf = bytearray(128)
    buf[:2] = b"MZ"
    struct.pack_into("<I", buf, 60, 64)
    buf[64:68] = b"PE\0\0"
    struct.pack_into("<H", buf, 68, 0x8664)
    struct.pack_into("<H", buf, 86, 0x2000)
    return bytes(buf)


class ModelSetTests(unittest.TestCase):
    def test_open_raw_with_dynamics_and_identify_dll(self) -> None:
        entries = [("base.raw", RAW), ("base.dyr", DYR), ("machine.dll", inert_header())]
        ws, group = open_study("base.raw", entries)
        self.assertIsInstance(ws, Workspace)
        self.assertEqual(ws.case.source_sha256, group.records[0]["sha256"])
        self.assertEqual(group.records[-1]["machine"], "x86-64")
        self.assertEqual(group.records[-1]["sha256"], sha256(inert_header()).hexdigest())
        self.assertNotIn("machine.dll", group.data)
        self.assertEqual(group.models[1]["id_field"], "2")
        self.assertEqual(group.models[1]["user_model"], "CustomMachine")
        self.assertEqual(json.loads(json.dumps(group.manifest()))["primary"], "base.raw")

    def test_reject_ambiguous_or_invalid_selection(self) -> None:
        for names in [[("A.raw", RAW), ("a.raw", RAW)], [("../A.raw", RAW)], [("A.raw", b"")]]:
            with self.subTest(names=names[0][0]), self.assertRaises(ValueError):
                checked_files(names[0][0], names)
        with self.assertRaises(ValueError):
            open_model_set("A.raw", {"A.raw": RAW, "B.sav": b"abc"})
        with self.assertRaises(ValueError):
            open_study("A.raw", [("A.raw", RAW), ("project.pscx", SOURCE)])
        for invalid in (b"abc", inert_header()[:80], inert_header()[:86] + bytes(42)):
            with self.assertRaises(ValueError):
                dll_machine(invalid)
        with self.assertRaises(ValueError):
            dyr_inventory(DYR[:-1])
        self.assertEqual(dyr_inventory("101 'USRMDL' '2' 'Réglage' 1 /".encode())[0]["user_model"], "Réglage")

    def test_embedded_line_event_is_identified_and_never_silently_dropped(self) -> None:
        source = b"101 'GENCLS' 1 5 0 /\nLine 'Toggle' Line_8 2.0 /"
        event = dyr_inventory(source)[1]
        self.assertEqual((event["model"], event["id_field"], event["event_time_field"]), ("Toggle", "Line_8", "2.0"))
        with self.assertRaisesRegex(ValueError, "embedded Toggle event"):
            validate_dyr(source, {(101, "1")})

    def test_bundled_dyr_matches_original_teaching_case_generators(self) -> None:
        from GNN.raw_interchange import _source_records
        source = (Path(__file__).resolve().parents[1] / "demo/psse/three_bus.dyr").read_bytes()
        _, tables = _source_records(RAW)
        ids = {(int(row[0]), row[1].strip()) for row in tables["generator"]}
        self.assertEqual(validate_dyr(source, ids), {"GENCLS": 2})

    def test_workspace_resolves_only_attached_matching_namespace(self) -> None:
        group = open_model_set("grid.pswx", {"grid.pswx": PSWX, "TestPlant.pscx": SOURCE})
        self.assertEqual(group.simulation_sets, ["Summer"])
        self.assertEqual([r["attached"] for r in group.references], ["TestPlant.pscx", None])
        with self.assertRaisesRegex(ValueError, "Namespace mismatch"):
            open_model_set("grid.pswx", {**group.data, "Controls.pslx": SOURCE})
        with self.assertRaises(ValueError):
            open_model_set("grid.pswx", {"grid.pswx": b"<!DOCTYPE workspace>" + PSWX})

    def test_pscad_external_objects_and_sources_retain_only_identity(self) -> None:
        _, group = open_study("TestPlant.pscx", [("TestPlant.pscx", SOURCE), ("model.dll", inert_header()),
                                                ("controls.f90", b"end"), ("model.lib", b"opaque fixture")])
        self.assertEqual(set(group.data), {"TestPlant.pscx"})
        self.assertEqual([r["role"] for r in group.records[1:]], ["External model DLL", "Fortran source", "External library"])
        self.assertEqual(group.records[1]["machine"], "x86-64")
        self.assertEqual(group.records[2]["sha256"], sha256(b"end").hexdigest())

    def test_native_pscad_library_must_match_registered_copy(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "TestPlant.pscx").write_bytes(SOURCE)
            (root / "Controls.pslx").write_bytes(b"installed library")
            manifest = root / "study.json"
            manifest.write_text(json.dumps(dict(project="TestPlant.pscx", libraries=["Controls.pslx"],
                                                  end_time_s=1.0, output_stem="test")))
            doc = open_project("TestPlant.pscx", SOURCE)
            catalog = {"Demo": manifest}
            with patch("GNN.aeg_emt.project_catalog", return_value=catalog):
                self.assertEqual(matching_project_catalog(doc, {}), {})
                self.assertEqual(matching_project_catalog(doc, {"controls.pslx": "0" * 64}), {})
                self.assertEqual(matching_project_catalog(doc, {"controls.pslx": sha256(b"installed library").hexdigest()}), catalog)

    def test_native_load_verifies_files_checks_status_and_releases_engine(self) -> None:
        with TemporaryDirectory() as temp, TemporaryDirectory() as stage:
            root, work = Path(temp), Path(stage)
            source = {"base.raw": RAW, "model.dyr": DYR, "first.dll": inert_header(), "second.dll": inert_header()}
            digests = {n: sha256(data).hexdigest() for n, data in source.items()}
            for name, blob in source.items():
                (root / name).write_bytes(blob)
            profile = root / "study.json"
            profile.write_text(json.dumps(dict(base="base.raw", dynamics="model.dyr", libraries=["second.dll", "first.dll"],
                                                bus_capacity=100, version="35.3.0", sha256=digests)))
            api = Mock()
            for name in ("psseinit", "read", "addmodellibrary", "dyre_new", "pssehalt_2"):
                getattr(api, name).return_value = 0
            api.psseversion.return_value = ("PSS/E", 35, 3, 0, "", "")
            report = load_installed(api, profile, work, digests)
            self.assertEqual(report["loaded_in_order"], ["base.raw", "second.dll", "first.dll", "model.dyr"])
            self.assertFalse(report["time_simulation_performed"])
            api.read.assert_called_once_with(0, str(work / "base.raw"))
            self.assertEqual([Path(c.args[0]).name for c in api.addmodellibrary.call_args_list], ["second.dll", "first.dll"])
            self.assertEqual((work / "model.dyr").read_bytes(), DYR)
            api.dyre_new.return_value = 5
            with self.assertRaisesRegex(PSSEError, "dyre_new"):
                load_installed(api, profile, work, digests)
            self.assertEqual(api.pssehalt_2.call_count, 2)
            (root / "first.dll").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_installed(api, profile, work, digests)
            self.assertEqual(api.psseinit.call_count, 2)
