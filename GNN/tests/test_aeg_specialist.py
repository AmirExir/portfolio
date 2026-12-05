"""Engineering and UI exchange checks for commands, study overlays and specialist engines."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from GNN.aeg_assistant import run_command
from GNN.aeg_case import load_demo
from GNN.aeg_dynamic_case import validate_dyr
from GNN.aeg_emt import read_channels, run_project
from GNN.aeg_scenario import open_scenario, save_scenario
from GNN.aeg_specialist import RECORDED, checked_trace
from GNN.aeg_workspace import Workspace


def channels(total: int = 2) -> dict[str, bytes]:
    """Create synthetic parser fixtures with distinct channels and two ordered sample times."""
    result = {"signals.inf": "\n".join(f'PGB({n}) Output Desc="Test {n}" Group="Main" Units="kV"'
                                      for n in range(1, total+1)).encode()}
    for i in range(0, total, 10):
        numbers = range(i + 1, min(i + 10, total) + 1)
        result[f"signals_{1+i//10:02d}.out"] = ("Synthetic title\n" + "\n".join(
            " ".join([str(t), *[str(n+t) for n in numbers]]) for t in (0, 1))).encode()
    return result


class SourceTests(unittest.TestCase):
    def test_commands_restore_and_reject_ambiguous_inputs(self):
        case = load_demo("ieee24")
        ws = Workspace(case)
        command = lambda text: run_command(case, text, ws.execute)
        command("open bus view 10")
        self.assertEqual(ws.visible, {10})
        self.assertFalse(ws.edits)
        command("grow from bus 10")
        self.assertGreater(len(ws.visible), 1)
        command("take bus 10 out of service")
        self.assertEqual(ws.edits, {"bus:10": False})
        command("close bus 10")
        self.assertFalse(ws.edits)
        command("open line 3")
        self.assertEqual(ws.edits, {"line:3": False})
        with self.assertRaises(ValueError):
            command("open line 3 and solve")
        copy = open_scenario(case, save_scenario(ws))
        self.assertEqual(copy.edits, ws.edits)
        plain = json.loads(save_scenario(ws))
        for update in ({"source_sha256": "wrong"}, {"edits": {"line:3": "false"}}, {"edits": {"bad": True}},
                       {"criteria": {"high_pu": 1.05}}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                open_scenario(case, json.dumps({**plain, **update}).encode())
        command("undo edit")
        command("please run power flow")
        self.assertEqual(ws.report["status"], "converged")
        self.assertIsInstance(command("which buses have low voltage?"), str)
        self.assertIsNotNone(ws.report)

    def test_dyr_machine_identity_parameters_and_unknown_models(self):
        gen = {(10, "1")}
        self.assertEqual(validate_dyr(b"10 'GENCLS' 1 3.5 1 /", gen), {"GENCLS": 1})
        for text in ("11 'GENCLS' 1 3.5 1 /", "10 'GENCLS' 1 3.5 /", "10 'GENCLS' 1 3.5 nan /",
                     "10 'GENCLS' 1 3.5 1", "10 'USRMDL' 1 3 4 /", "10 'TGOV1' 1 1 2 3 4 5 6 7 /",
                     "10 'GENCLS' 1 3.5 1 / 10 'GENCLS' 1 3.5 1 /"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_dyr(text.encode(), gen)

    def test_packaged_recorded_run_checks_trace_identity(self):
        report = json.loads((RECORDED / "kundur.json").read_bytes())
        data = gzip.decompress((RECORDED / "kundur.csv.gz").read_bytes())
        trace = checked_trace(report, data)
        self.assertEqual(len(trace), 2888)
        self.assertEqual(trace.shape[1], 11)
        self.assertEqual(trace.time_s.iloc[-1], 12.0)
        self.assertLess(trace.bus_5_vm_pu.min(), 0.1)
        with self.assertRaisesRegex(ValueError, "checksum"):
            checked_trace(report, data+b"\n")


class ExchangeTests(unittest.TestCase):
    def test_multiblock_order_labels_and_rejections(self):
        files = channels(12)
        meta, frame = read_channels(files)
        self.assertEqual(frame.PGB_12.tolist(), [12, 13])
        self.assertEqual(meta["channels"][-1]["unit"], "kV")
        for patch_files in ({"signals_02.out": b"0 1 2\n2 3 4"}, {"signals_01.out": b"0 nan\n1 2"},
                            {"other_02.out": files["signals_02.out"]}, {"signals.inf": files["signals.inf"]*2}):
            with self.subTest(patch=list(patch_files)), self.assertRaises(ValueError):
                read_channels({**files, **patch_files})
        with self.assertRaisesRegex(ValueError, "blocks"):
            read_channels({k: v for k, v in files.items() if k != "signals_01.out"})

    def test_nonfinite_first_sample_is_not_a_project_title(self):
        sample = channels(1)
        sample["signals_01.out"] = b"NaN 0\n1 2\n2 3"
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            read_channels(sample)

    def test_configured_pscad_bridge_requires_fresh_complete_output(self):
        # This tests the official automation interface contract, not a vendor runtime.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "validation.pscx").write_bytes(b"test-only project")
            manifest = root / "study.json"
            config = {"project": "validation.pscx", "output_stem": "signals", "end_time_s": 1}
            manifest.write_text(json.dumps(config))
            for name, data in channels().items():
                (root / name).write_bytes(data)
            app, project = Mock(), Mock()
            app.project.return_value = project
            project.messages.return_value = []
            project.output.return_value = "test runtime log"
            launch = Mock(return_value=app)
            module = ModuleType("mhi")
            module.pscad = SimpleNamespace(launch=launch)
            def simulate() -> None:
                stage = Path(app.load.call_args.args[-1]).parent
                self.assertNotEqual(stage, root)
                self.assertFalse((stage / "signals.inf").exists())
                for name, data in channels().items():
                    (stage / name).write_bytes(data)
            with patch.dict(sys.modules, {"mhi": module}), patch("GNN.aeg_emt.version", return_value="test"):
                with self.assertRaisesRegex(RuntimeError, "newly generated"):
                    run_project(manifest)
                project.run.side_effect = simulate
                meta, result = run_project(manifest)
                self.assertEqual(meta["source"], "Native PSCAD execution")
                self.assertEqual(result.time_s.to_list(), [0, 1])
                manifest.write_text(json.dumps({**config, "end_time_s": 2}))
                with self.assertRaisesRegex(RuntimeError, "horizon"):
                    run_project(manifest)
                project.messages.return_value = [SimpleNamespace(status="error", text="test error")]
                with self.assertRaisesRegex(RuntimeError, "build error"):
                    run_project(manifest)
            self.assertEqual(app.quit.call_count, 4)
            self.assertEqual((root / "validation.pscx").read_bytes(), b"test-only project")
