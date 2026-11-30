"""Offline regressions for the stock event calendar in the ERCOT dashboard."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ERCOTAPI import ercotapi, market_events_panel as panel


def event(day: str, title: str, status: str, **overrides: object) -> dict:
    return {
        "title": title,
        "date": day,
        "status": status,
        "expectation": "Test estimate",
        "outcome": "",
        "bias": "Uncertain",
        "interpretation": "The equity reaction depends on the surprise.",
        "source": "Test source",
        "url": "https://example.org/source",
        **overrides,
    }


def report(events: list[dict], warnings: list[str]) -> dict:
    return {"schema_version": 1, "as_of": "2026-04-04T02:00:00Z", "symbols": ["XYZ"],
            "events": events, "warnings": warnings}


class MarketEventsPanelTests(unittest.TestCase):
    def test_streamlit_launch_from_dashboard_directory_imports_shared_calendar(self) -> None:
        result = subprocess.run(
            [sys.executable, "-c", "import market_events_panel"],
            cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_public_view_shows_evidence_and_staleness_and_can_refresh_sources(self) -> None:
        data = report([
            event("2026-04-01", "XYZ earnings", "reported", outcome="EPS $1.10", bias="Bullish",
                  expectation_as_of="2026-03-31T22:30:00Z", expectation_url="https://example.org/estimate"),
            event("2026-04-03", "ABC earnings", "awaiting_result", stale=True,
                  last_verified_at="2026-04-03T23:00:00Z"),
            event("2026-04-09", "Fed decision", "scheduled", date_note="Provisional date"),
        ], ["Earnings feed partially unavailable"])
        app = AppTest.from_string("from ERCOTAPI.ercotapi import main\nmain()", default_timeout=30)
        app.query_params["view"] = "market-events"
        with patch.object(panel, "get_market_event_report", return_value=data) as get_report, \
             patch.object(ercotapi, "ErcotAPI", side_effect=AssertionError("Unexpected ERCOT API call")), \
             patch.object(ercotapi, "get_latest_news_by_prefix", side_effect=AssertionError("Unexpected news call")):
            app.run()
            self.assertFalse(app.exception)
            get_report.assert_called_once_with(panel.DEFAULT_DIRECTORY, force=False)
            self.assertEqual([entry.label for entry in app.expander], [
                "Fri, Apr 03, 2026 · ABC earnings · Awaiting result · Cached",
                "Thu, Apr 09, 2026 · Fed decision · Scheduled",
                "Wed, Apr 01, 2026 · XYZ earnings · Reported · Bullish",
            ])
            self.assertIn("EPS $1.10", [item.value for item in app.text])
            self.assertEqual([item.value for item in app.warning], [
                "Earnings feed partially unavailable",
                "The latest source check could not verify this event. Last verified Apr 03, 2026 06:00 PM CDT.",
            ])
            captions = [item.value for item in app.caption]
            self.assertIn("Calendar as of Apr 03, 2026 09:00 PM CDT · Event dates use U.S. Eastern time.", captions)
            self.assertIn("Estimate observed Mar 31, 2026 05:30 PM CDT", captions)
            self.assertIn("Provisional date", captions)
            self.assertIn("https://example.org/estimate", [item.proto.url for item in app.get("link_button")])
            # AppTest serializes even a single-select pills widget as a list.
            app.get("button_group")[0].set_value(["Stock Market Calendar"])
            next(button for button in app.button if button.label == "Refresh data").click().run()
            self.assertFalse(app.exception)
            get_report.assert_called_with(panel.DEFAULT_DIRECTORY, force=True)

    def test_missing_data_keeps_source_failure_visible(self) -> None:
        app = AppTest.from_file(str(Path(ercotapi.__file__)), default_timeout=30)
        app.query_params["view"] = "market-events"
        with patch.object(panel, "get_market_event_report", return_value=report([], ["Fed feed unavailable"])):
            app.run()
        self.assertFalse(app.exception)
        self.assertEqual([item.value for item in app.warning], ["Fed feed unavailable"])
        self.assertEqual([item.value for item in app.info],
                         ["This check returned no verified events in the monitored window."])
        self.assertFalse(app.expander)


if __name__ == "__main__":
    unittest.main()
