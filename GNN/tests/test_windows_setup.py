"""Exercise Windows setup selection, error handling and the desktop launch path."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from GNN import windows_setup


class WindowsSetupTests(unittest.TestCase):
    def test_build_matches_request_and_uses_dedicated_interpreter(self) -> None:
        with TemporaryDirectory(prefix="AEGLab setup ") as name:
            project = Path(name)
            (project / "requirements.txt").write_text("torch==2.8.0\n", encoding="utf-8")
            python = project / ".venv-windows" / "Scripts" / "python.exe"
            for device, suffix in (("cuda", "cu128"), ("cpu", "cpu")):
                with self.subTest(device=device), patch.object(subprocess, "run") as run:
                    windows_setup.install(project, device)
                    commands = [call.args[0] for call in run.call_args_list]
                    self.assertTrue(all(call.kwargs["check"] for call in run.call_args_list))
                    self.assertTrue(all(cmd[0] == python for cmd in commands[1:]))
                    self.assertIn(f"torch==2.8.0+{suffix}", commands[1])
                    self.assertIn(f"https://download.pytorch.org/whl/{suffix}", commands[1])
                    self.assertIn([python, "-m", "pip", "install", "-r", project / "requirements.txt"], commands)
                    self.assertEqual(commands[-1], [python, "-m", "GNN.gnn_runtime_check", "--device", device])
                    self.assertEqual(run.call_args.kwargs["cwd"], project.parent)

    def test_install_failure_stops_before_device_check(self) -> None:
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "venv")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                windows_setup.install(windows_setup.PROJECT, "cuda")
            self.assertEqual(run.call_count, 1)

    def test_existing_unrelated_folder_is_untouched(self) -> None:
        with TemporaryDirectory() as name:
            project = Path(name)
            (project / ".venv-windows").mkdir()
            (project / "requirements.txt").write_text("torch==2.8.0\n", encoding="utf-8")
            with patch.object(subprocess, "run") as run, self.assertRaisesRegex(ValueError, "already exists"):
                windows_setup.install(project, "cpu")
            run.assert_not_called()

    @unittest.skipUnless(
        os.name == "nt" and (windows_setup.PROJECT / ".venv-windows" / "Scripts" / "python.exe").is_file(),
        "needs Windows cmd.exe and the environment created by Set up AEGLab.cmd",
    )
    def test_windows_desktop_launcher_from_another_directory(self) -> None:
        launcher = windows_setup.PROJECT / "Open AEGLab Desktop.cmd"
        with TemporaryDirectory(prefix="AEGLab launch ") as name:
            result = subprocess.run(
                [os.environ["COMSPEC"], "/d", "/c", "call", str(launcher), "--help"],
                cwd=name, capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        self.assertIn("--solve", result.stdout)
