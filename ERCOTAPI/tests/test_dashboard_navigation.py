"""Offline checks for the ERCOT dashboard's public navigation."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ERCOTAPI import ercotapi


class DashboardNavigationTests(unittest.TestCase):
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
