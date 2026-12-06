"""Native study scopes, attachment edit retention and session-visible result provenance."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from streamlit.runtime.pages_manager import PagesManager

from GNN.aeg_emt import project_run_inputs, run_project
from GNN.aeg_model_set import open_model_set
from GNN.aeg_models_ui import replace_companions
from GNN.tests.test_aeg_model_set import PSWX, inert_header
from GNN.tests.test_aeg_pscad_file import SOURCE


class NativeScopeTests(unittest.TestCase):
    def test_project_specific_workspace_libraries_and_case_edits(self) -> None:
        controls = SOURCE.replace(b'TestPlant', b'Controls')
        extra = SOURCE.replace(b'TestPlant', b'Other')
        workspace = PSWX.replace(b'</projects>', b'<project name="Other" type="library" filepath="Other.pslx"/></projects>')
        files = {"study.pswx": workspace, "TestPlant.pscx": SOURCE, "Controls.pslx": controls, "Other.pslx": extra}
        group = open_model_set("study.pswx", files)
        # This sibling workspace library belongs to a different project.
        group.projects["Other.pslx"].change("Main", 85, "R", "7.2")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "TestPlant.pscx").write_bytes(SOURCE)
            (root / "Controls.pslx").write_bytes(controls)
            manifest = root / "study.json"
            config = dict(project="TestPlant.pscx", libraries=["Controls.pslx"], end_time_s=1, output_stem="signals")
            manifest.write_text(json.dumps(config))
            pins = project_run_inputs(manifest, group)
            external = open_model_set("TestPlant.pscx", {"TestPlant.pscx": SOURCE, "model.obj": b"test model identity"})
            with self.assertRaisesRegex(ValueError, "native PSCAD host"):
                project_run_inputs(manifest, external)
            self.assertEqual(pins.libraries, (("Controls.pslx", sha256(controls).hexdigest()),))
            self.assertEqual(project_run_inputs(manifest), pins)
            report = dict(manifest_sha256=pins.manifest_sha256, source_project_sha256=pins.project_sha256,
                          library_sha256=dict(pins.libraries))
            self.assertTrue(pins.matches_report(report))
            standalone_with_extras = open_model_set("TestPlant.pscx", {k: v for k, v in files.items() if k != "study.pswx"})
            with self.assertRaisesRegex(ValueError, "outside the selected project"):
                project_run_inputs(manifest, standalone_with_extras)
            incomplete = open_model_set("study.pswx", {"study.pswx": workspace, "TestPlant.pscx": SOURCE})
            with self.assertRaisesRegex(ValueError, "required library controls"):
                project_run_inputs(manifest, incomplete)
            group.projects["Controls.pslx"].change("Main", 85, "R", "7.2")
            with self.assertRaisesRegex(ValueError, "edited library controls"):
                project_run_inputs(manifest, group)
            group.projects["Controls.pslx"].edits.clear()
            (root / "Controls.pslx").write_bytes(controls + b'\n')
            with self.assertRaisesRegex(ValueError, "differs from the registered"):
                project_run_inputs(manifest, group)
            self.assertFalse(project_run_inputs(manifest).matches_report(report))
            with self.assertRaisesRegex(ValueError, "staged PSCAD libraries"):
                run_project(manifest, inputs=pins)
            manifest.write_text(json.dumps({**config, "end_time_s": 12}))
            with self.assertRaisesRegex(ValueError, "settings changed"):
                run_project(manifest, inputs=pins)

    def test_replace_and_clear_preserve_work_or_report_the_conflict(self) -> None:
        group = open_model_set("TestPlant.pscx", {"TestPlant.pscx": SOURCE, "library.pslx": SOURCE})
        group.projects["TestPlant.pscx"].change("Main", 85, "R", "7.2")
        group.projects["library.pslx"].change("Main", 85, "R", "4.2")
        retained = replace_companions(group, [("library.pslx", SOURCE)])
        self.assertEqual(retained.edits, group.edits)
        with self.assertRaisesRegex(ValueError, "unsaved edits in library.pslx"):
            replace_companions(group, [])
        with self.assertRaisesRegex(ValueError, "unsaved edits in library.pslx"):
            replace_companions(group, [("library.pslx", SOURCE + b'\n')])
        group.projects["library.pslx"].edits.clear()
        primary = replace_companions(group, [])
        self.assertIs(primary.projects["TestPlant.pscx"], group.projects["TestPlant.pscx"])
        self.assertEqual([r["filename"] for r in primary.records], ["TestPlant.pscx"])
        original = open_model_set("model.dll", {"base.sav": b"case", "model.dll": inert_header()})
        only_dll = replace_companions(original, [])
        self.assertEqual(only_dll.records, [original.records[1]])
        self.assertEqual(only_dll.data, {})

    def test_psse_report_tracks_selected_profile_and_edited_source(self) -> None:
        source = """
import streamlit as st
from types import SimpleNamespace
from GNN.aeg_model_set import open_model_set
from GNN.aeg_models_ui import _psse_models
group = open_model_set("study.sav", {"study.sav": b"case"})
st.session_state.aeg_native_document = SimpleNamespace(
    edits={"one": 1}, report={"source_file_sha256": group.records[0]["sha256"]})
_psse_models(group)
"""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {name: root / name for name in ["First", "Second"]}
            for name, path in paths.items():
                path.write_text(name)
            def completed(path, records):
                return {"profile_sha256": sha256(path.read_bytes()).hexdigest()}
            # This single-page fixture shares a process with multipage GUI tests.
            with patch.object(PagesManager, "uses_pages_directory", False), \
                    patch("GNN.aeg_psse_native.matching_profiles", return_value=paths), \
                    patch("GNN.aeg_psse_native.native_preflight", side_effect=completed):
                app = AppTest.from_string(source).run()
                self.assertIn("1 working edit", app.warning[0].value)
                app.button[0].click().run()
                self.assertEqual(len(app.json), 1)
                app.selectbox[0].select("Second").run()
                self.assertEqual(len(app.json), 0)
                app.selectbox[0].select("First").run()
                self.assertEqual(len(app.json), 1)
                paths["First"].write_text("revised profile")
                app.run()
                self.assertEqual(len(app.json), 0)
                self.assertFalse(app.exception)
