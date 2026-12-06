"""Verify the approved-source PSCAD working bridge against an isolated mocked runtime."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mhi

from GNN.aeg_emt import matching_project_catalog, run_project
from GNN.aeg_pscad_file import open_project
from GNN.tests.test_aeg_pscad_file import SOURCE
from GNN.tests.test_aeg_specialist import channels


class EditedProjectRunTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "installed"
        self.root.mkdir()
        self.file = self.root / "TestPlant.pscx"
        self.file.write_bytes(SOURCE)
        self.manifest = self.root / "study.json"
        self.config = {"project": self.file.name, "output_stem": "signals", "end_time_s": 1}
        self.manifest.write_text(json.dumps(self.config))
        self.doc = open_project(self.file.name, SOURCE)
        self.doc.change("Main", 85, "R", "6.75")
        self.app = Mock()
        self.model = self.app.project.return_value
        self.model.messages.return_value = []
        self.model.output.return_value = "test runtime output"
        self.launch = Mock(return_value=self.app)
        for setting in (patch("GNN.aeg_emt.project_catalog", return_value={"Approved": self.manifest}),
                        patch.object(mhi, "pscad", SimpleNamespace(launch=self.launch), create=True),
                        patch("GNN.aeg_emt.version", return_value="test")):
            setting.start()
            self.addCleanup(setting.stop)

    def test_verified_native_writer_stages_into_private_copy_and_attests_run_bytes(self) -> None:
        self.assertEqual(matching_project_catalog(self.doc), {"Approved": self.manifest})
        observed = []
        def simulate() -> None:
            staged = Path(self.app.load.call_args.args[-1])
            self.assertNotEqual(staged.parent, self.root)
            self.assertEqual(staged.name, self.doc.filename)
            reopened = open_project(staged.name, staged.read_bytes())
            self.assertEqual(reopened.name, "TestPlant")
            self.assertEqual(reopened.sheets["Main"][0]["parameters"]["R"], "6.75 [ohm]")
            self.assertEqual(reopened.sheets["Main"][1], self.doc.sheets["Main"][1])
            observed.append(sha256(staged.read_bytes()).hexdigest())
            for name, data in channels().items():
                (staged.parent / name).write_bytes(data)
        self.model.run.side_effect = simulate
        meta, data = run_project(self.manifest, document=self.doc)
        self.assertEqual(meta["source_project_sha256"], sha256(SOURCE).hexdigest())
        self.assertEqual(meta["project_sha256"], observed[0])
        self.assertNotEqual(meta["project_sha256"], meta["source_project_sha256"])
        self.assertEqual(meta["parameter_edits"], [{"sheet": "Main", "component_id": 85, "parameter": "R", "value": "6.75 [ohm]"}])
        self.assertEqual(data.time_s.tolist(), [0., 1.])
        self.assertEqual(self.file.read_bytes(), SOURCE)
        self.assertEqual(self.doc.sheets["Main"][0]["parameters"]["R"], "5.0 [ohm]")
        self.assertFalse((self.root / "signals.inf").exists())
        self.manifest.write_text(json.dumps({**self.config, "end_time_s": 2.0}))
        with self.assertRaisesRegex(RuntimeError, "horizon"):
            run_project(self.manifest, document=self.doc)
        self.assertEqual(self.app.quit.call_count, 2)

    def test_invalid_identity_edits_escape_and_unlisted_manifests_fail_before_launch(self) -> None:
        self.file.write_bytes(SOURCE + b"\n")
        self.assertEqual(matching_project_catalog(self.doc), {})
        with self.assertRaisesRegex(ValueError, "source bytes"):
            run_project(self.manifest, document=self.doc)
        self.file.write_bytes(SOURCE)
        self.doc.edits[("Main", 85, "R")] = "6.75 [kV]"
        with self.assertRaisesRegex(ValueError, "unit"):
            run_project(self.manifest, document=self.doc)
        self.doc.edits.clear()
        self.doc.edits[("Main", 222, "R")] = "5 [ohm]"
        with self.assertRaisesRegex(ValueError, "unique component"):
            run_project(self.manifest, document=self.doc)
        self.doc.edits.clear()
        with self.assertRaisesRegex(ValueError, "filename"):
            run_project(self.manifest, document=open_project("renamed.pscx", SOURCE))
        self.manifest.write_text(json.dumps({**self.config, "project": "../TestPlant.pscx"}))
        self.assertFalse(matching_project_catalog(self.doc))
        with self.assertRaisesRegex(ValueError, "manifest"):
            run_project(self.manifest, document=self.doc)
        self.manifest.write_text(json.dumps(self.config))
        other = self.root.parent / "unlisted.json"
        other.write_text(self.manifest.read_text())
        with self.assertRaisesRegex(ValueError, "operator-installed"):
            run_project(other, document=self.doc)
        self.launch.assert_not_called()
