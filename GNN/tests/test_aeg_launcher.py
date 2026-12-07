"""Local routing must preserve existing sessions and identify the actual application process."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from GNN import aeg_launcher as launcher


class LauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        for name in ("pages", "tests", "demo", "equipment_component", "runs/reference"):
            (self.root / "GNN" / name).mkdir(parents=True)
        self.touch(launcher.ENTRY, 100)
        self.touch("GNN/pages/7_AEGLab.py", 120)

    def touch(self, name: str | Path, epoch: int) -> None:
        path = self.root / name
        path.write_text("")
        os.utime(path, (epoch, epoch))

    def test_runtime_mtime_tracks_app_modules_and_assets(self) -> None:
        for name in ("GNN/tests/test_gui.py", "GNN/AEGLAB.md", "GNN/Open AEGLab.command",
                     "GNN/aeg_launcher.py", "GNN/demo/README.md"):
            self.touch(name, 130)
        self.assertEqual(launcher.runtime_mtime(self.root), 120)
        self.touch("GNN/demo/weights.gmodel", 140)
        self.assertEqual(launcher.runtime_mtime(self.root), 140)
        for epoch, extension in enumerate(("cir", "olx", "dyr", "flt", "idv", "py.txt"), start=141):
            self.touch(f"GNN/demo/study.{extension}", epoch)
            self.assertEqual(launcher.runtime_mtime(self.root), epoch)

        self.touch("GNN/equipment_component/equipment.js", 160)
        self.assertEqual(launcher.runtime_mtime(self.root), 160)

    def test_same_repo_entrypoint_and_process_start_required(self) -> None:
        process = Mock()
        process.create_time.return_value = 120.01
        process.cwd.return_value = str(self.root)
        with patch.dict("sys.modules", {"psutil": Mock(Process=Mock(return_value=process))}):
            for prefix in (["python", "-m", "streamlit", "run"], ["python", "/venv/bin/streamlit", "run"],
                           ["/venv/bin/streamlit", "run"]):
                process.cmdline.return_value = [*prefix, str(launcher.ENTRY), "--server.port=8541"]
                self.assertTrue(launcher._current(123, self.root, 120))
            process.cwd.return_value = str(self.root / "other")
            self.assertFalse(launcher._current(123, self.root, 120))
            process.cwd.return_value = str(self.root)
            process.cmdline.return_value = ["python", "-m", "streamlit", "run", "different.py", str(launcher.ENTRY)]
            self.assertFalse(launcher._current(123, self.root, 120))
            process.cmdline.return_value = ["python", "-m", "streamlit", "run", str(launcher.ENTRY)]
            process.create_time.return_value = 119.99
            self.assertFalse(launcher._current(123, self.root, 120))

    def test_reuse_fresh_listener_before_gaps_and_skip_unavailable_ports(self) -> None:
        owners = {8540: {123}, 8542: {234}, 8543: {345, 456}, 8544: {567}}
        with patch.object(launcher, "_listeners", return_value=owners), \
                patch.object(launcher, "_current", side_effect=lambda pid, *args: pid in {234, 567}), \
                patch.object(launcher, "_healthy", side_effect=lambda port: port == 8544), \
                patch.object(launcher, "_free", side_effect=lambda port: port >= 8545):
            self.assertEqual(launcher.select_route(self.root, 8540), launcher.Route(8544, 567))
            owners.pop(8544)
            self.assertEqual(launcher.select_route(self.root, 8540), launcher.Route(8545))
        with self.assertRaisesRegex(ValueError, "65535"):
            launcher.select_route(self.root, 65536)

    @unittest.skipUnless(os.name == "posix", "Finder launcher uses a POSIX process lock")
    def test_browser_opens_only_after_the_new_child_owns_the_listener(self) -> None:
        child = Mock(pid=765)
        child.poll.return_value = None
        child.wait.return_value = 0
        attempt = [launcher.Route(8541)]
        with patch.object(launcher, "gettempdir", return_value=str(self.root)), \
                patch.object(launcher, "select_route", side_effect=attempt), \
                patch.object(launcher.subprocess, "Popen", return_value=child) as start, \
                patch.object(launcher, "_healthy", return_value=True), \
                patch.object(launcher, "_listeners", side_effect=[{8541: {999}}, {8541: {765}}]), \
                patch.object(launcher.time, "sleep") as pause, \
                patch.object(launcher.subprocess, "run") as open_browser:
            self.assertEqual(launcher.launch(self.root, 8540), 0)
            self.assertIn("--server.port=8541", start.call_args.args[0])
            pause.assert_called_once()
            open_browser.assert_called_once_with(["/usr/bin/open", "http://127.0.0.1:8541/AEGLab"], check=True)
            child.terminate.assert_not_called()
            child.kill.assert_not_called()
