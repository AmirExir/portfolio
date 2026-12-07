"""Keep a second browser session's source notification from breaking an active import."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module, invalidate_caches
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from streamlit.watcher import local_sources_watcher
from streamlit.watcher.local_sources_watcher import LocalSourcesWatcher


class CloudReloadTests(unittest.TestCase):
    def test_same_change_from_two_sessions_preserves_the_new_module_during_import(self) -> None:
        with TemporaryDirectory() as scratch:
            source = Path(scratch).resolve() / "aeg_test_reload_case.py"
            source.write_text("def reading(bus): return bus\n", encoding="utf-8")
            # The updated module signals when the import machinery has inserted it into sys.modules.
            gate = ModuleType("aeg_test_import_gate")
            gate.entered, gate.resume = Event(), Event()
            self.assertNotIn(gate.__name__, sys.modules)
            self.assertNotIn(source.stem, sys.modules)
            sys.modules[gate.__name__] = gate
            self.addCleanup(sys.modules.pop, gate.__name__)
            self.addCleanup(sys.modules.pop, source.stem, None)
            pages = Mock(main_script_path=str(source))
            pages.get_pages.return_value = {}
            with patch.object(sys, "path", [str(source.parent), *sys.path]), \
                 patch.object(local_sources_watcher, "PathWatcher", Mock()):
                original = import_module(source.stem)
                self.assertEqual(original.reading(330), 330)
                first, second = LocalSourcesWatcher(pages), LocalSourcesWatcher(pages)
                for watcher in (first, second):
                    self.addCleanup(watcher.close)
                    watcher._register_watcher(str(source), source.stem)

                source.write_text(
                    "from aeg_test_import_gate import entered, resume\n"
                    "entered.set()\n"
                    "if not resume.wait(10): raise RuntimeError('Timed out waiting for second session')\n"
                    "def reading(bus, *, unit): return (bus, unit)\n",
                    encoding="utf-8",
                )
                invalidate_caches()
                first.on_path_changed(str(source))
                self.assertIs(sys.modules.get(source.stem), original,
                              "A file-change callback evicted a live study module before the next run")
                # A browser can open after the checkout. It must import the updated API
                # even though its own watcher never received the file-change event.
                fresh_session = LocalSourcesWatcher(pages)
                self.addCleanup(fresh_session.close)
                fresh_session.on_script_run()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    active_import = pool.submit(import_module, source.stem)
                    try:
                        self.assertTrue(gate.entered.wait(10), "The new module did not start importing")
                        importing = sys.modules[source.stem]
                        second.on_path_changed(str(source))
                        second.on_script_run()
                        self.assertIs(sys.modules.get(source.stem), importing,
                                      "A duplicate checkout notification interrupted the new import")
                    finally:
                        gate.resume.set()
                    updated = active_import.result(timeout=10)
                self.assertIsNot(updated, original)
                self.assertEqual(updated.reading(330, unit="pu"), (330, "pu"))
