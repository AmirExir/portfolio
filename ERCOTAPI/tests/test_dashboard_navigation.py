"""Offline checks for the ERCOT dashboard's public navigation."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ERCOTAPI import ercotapi


class DashboardNavigationTests(unittest.TestCase):
    def test_main_view_displays_the_complete_brief_with_sources_and_age(self) -> None:
        item = {
            "name": "ercot_news_summary_2020-01-05T12-00-00-000Z.txt",
            "content": (
                "- **First item** with [source](https://example.org/one)\n"
                "- **Second item** with a qualifier and https://example.org/two"
            ),
        }
        app = AppTest.from_string("from ERCOTAPI.ercotapi import main\nmain()")
        with (
            patch.object(ercotapi, "get_latest_news_by_prefix", return_value=item),
            patch.dict(os.environ, {"ERCOT_USERNAME": ""}),
            patch.object(ercotapi.st, "secrets", {}),
        ):
            app.run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertIn(item["content"], [block.value for block in app.main.markdown])
        self.assertTrue(any("ERCOT Intelligence Brief" in block.value for block in app.main.markdown))
        self.assertTrue(any(
            item["name"] in block.value and "Published Jan 05, 2020 06:00 CT" in block.value
            for block in app.main.caption
        ))
        self.assertTrue(any("no recent published brief" in block.value for block in app.main.info))
        self.assertIn("Refresh data", [button.label for button in app.main.button])
        self.assertEqual(
            {link.label for link in app.main.get("link_button")},
            {"ERCOT Assistant", "Telegram", "Lovable App", "API Credentials"},
        )

    def test_default_and_retired_calendar_link_open_grid_operations(self) -> None:
        for view in ("", "market-events"):
            with self.subTest(view=view):
                app = AppTest.from_string("from ERCOTAPI.ercotapi import main\nmain()")
                if view:
                    app.query_params["view"] = view
                with (
                    patch.object(ercotapi, "get_latest_news_by_prefix", return_value=None) as news,
                    patch.dict(os.environ, {"ERCOT_USERNAME": ""}),
                    patch.object(ercotapi.st, "secrets", {}),
                ):
                    app.run()
                self.assertFalse(app.exception, [item.message for item in app.exception])
                navigation = app.get("button_group")[0]
                self.assertEqual(navigation.value, "Grid Operations & Analytics")
                self.assertNotIn("Stock Market Calendar", [option.content for option in navigation.options])
                news.assert_called_once()
