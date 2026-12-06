"""A minimal PSCAD XML project tests native copy semantics without a licensed EMT runtime."""
import unittest

from GNN.aeg_pscad_file import open_project, save_project

# Authored fixture with component/relative wire positions and a unit-bearing literal.
SOURCE = b"""<project name="TestPlant" version="5.1.0" Target="EMTDC">
<definitions><Definition classid="UserCmpDefn" name="Main" id="71"><schematic classid="UserCanvas">
<User classid="UserCmp" defn="master:resistor" id="85" x="36" y="18">
<paramlist name=""><param name="R" value="5.0 [ohm]"/><param name="Name" value="LoadR"/>
</paramlist></User><Wire classid="WireOrthogonal" id="86" x="72" y="18">
<vertex x="0" y="0"/><vertex x="36" y="0"/></Wire></schematic></Definition></definitions>
</project>"""


class ProjectFileTests(unittest.TestCase):
    def test_native_copy_uses_original_geometry_and_units(self) -> None:
        doc = open_project("TestPlant.pscx", SOURCE)
        self.assertEqual(doc.sheets["Main"][1]["vertices"], [(72, 18), (108, 18)])
        doc.change("Main", 85, "R", "6.75")
        name, data = save_project(doc, "StudyCopy")
        result = open_project(name, data)
        self.assertEqual(result.name, "StudyCopy")
        self.assertEqual(result.sheets["Main"][0]["parameters"], {"R": "6.75 [ohm]", "Name": "LoadR"})
        self.assertEqual(open_project(doc.filename, doc.source).sheets["Main"][0]["parameters"]["R"], "5.0 [ohm]")
        doc.change("Main", 85, "R", "5")
        self.assertFalse(doc.edits)

    def test_supported_library_keeps_its_namespace(self) -> None:
        doc = open_project("TestPlant.pslx", SOURCE)
        doc.change("Main", 85, "R", "8")
        name, blob = save_project(doc, "PlantLibrary")
        restored = open_project(name, blob)
        self.assertEqual(name, "PlantLibrary.pslx")
        self.assertEqual(restored.name, "TestPlant")
        self.assertEqual(restored.sheets["Main"][0]["parameters"]["R"], "8 [ohm]")

    def test_invalid_file_or_parameter_never_replaces_source(self) -> None:
        doc = open_project("TestPlant.pscx", SOURCE)
        for value in ("1 [kV]", "nan", "1e400", "1+2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                doc.change("Main", 85, "R", value)
        with self.assertRaises(ValueError):
            doc.change("Main", 85, "Name", "20")
        with self.assertRaises(ValueError):
            save_project(doc, "../source")
        for data in (b"<xml/>", b"<!DOCTYPE project>" + SOURCE, b"\x00", SOURCE.replace(b'id="86"', b'id="85"')):
            with self.assertRaises(ValueError):
                open_project("TestPlant.pscx", data)
        self.assertEqual(doc.source, SOURCE)
        self.assertFalse(doc.edits)
