"""Calendar cache, source coverage and pre-release quote regression checks."""

from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from market_agent import fed_expectations as fed
from market_agent import market_event_report as reports

NOW = datetime(2026, 1, 26, 12, tzinfo=timezone.utc)
DAY = date(2026, 1, 28)


def _event(symbol="", day=DAY, status="scheduled"):
    return {
        "event_id": f"{symbol or 'fed'}:{day}", "symbol": symbol, "title": symbol or "FOMC",
        "kind": "earnings" if symbol else "fed", "date": day.isoformat(), "status": status,
        "expectation": "Unavailable", "bias": "Uncertain", "interpretation": "Uncertain",
    }


def _contract():
    ticker = "KXFEDDECISION-26JAN"
    return {"event": {"series_ticker": "KXFEDDECISION", "event_ticker": ticker, "mutually_exclusive": True,
                      "strike_date": "2026-01-28T19:00:00Z", "markets": [{
                          "event_ticker": ticker, "ticker": ticker + "-H25", "status": "active",
                          "yes_bid_dollars": "0.69", "yes_ask_dollars": "0.71", "volume_24h_fp": "78.00",
                          "close_time": "2026-01-28T18:59:00Z",
                      }]}}


class FedExpectationsTest(unittest.TestCase):
    def test_match_requires_correct_date_open_contract_and_traded_majority(self):
        data = _contract()
        quote = fed.parse_fed_quote(data, DAY, NOW)
        self.assertIn("70.0%", quote["expectation"])
        self.assertIn("25 bp hike", quote["expectation"])
        self.assertIsNone(fed.parse_fed_quote(data, date(2026, 1, 27), NOW))
        self.assertIsNone(fed.parse_fed_quote(data, DAY, datetime(2026, 1, 28, 19, tzinfo=timezone.utc)))
        for key, value in {"yes_bid_dollars": ".50", "yes_ask_dollars": ".99", "volume_24h_fp": "0",
                           "status": "settled", "result": "yes"}.items():
            with self.subTest(key=key):
                data = _contract()
                data["event"]["markets"][0][key] = value
                self.assertIsNone(fed.parse_fed_quote(data, DAY, NOW))

    def test_official_result_compares_only_to_recent_pre_release_observation(self):
        result_time = datetime(2026, 1, 28, 19, tzinfo=timezone.utc)
        quote = fed.parse_fed_quote(_contract(), DAY, result_time - timedelta(hours=2))
        for actual, bias in ((0, "Bullish"), (25, "Neutral"), (50, "Bearish")):
            result = dict(_event(status="reported"), change_bps=actual, released_at=result_time.isoformat())
            fed.add_fed_expectation(result, quote, result_time)
            self.assertEqual(result["bias"], bias)
            self.assertEqual(result["expectation_as_of"], quote["expectation_as_of"])
        early_release = dict(_event(status="reported"), change_bps=25,
                             released_at=(result_time - timedelta(hours=3)).isoformat())
        fed.add_fed_expectation(early_release, quote, result_time)
        self.assertNotIn("expected_bucket", early_release)
        older_quote = fed.parse_fed_quote(_contract(), DAY, NOW)
        result = dict(_event(status="reported"), change_bps=25, released_at=result_time.isoformat())
        fed.add_fed_expectation(result, older_quote, result_time)
        self.assertEqual(result["bias"], "Uncertain")

    def test_quote_survives_gap_between_contract_closing_and_statement_arrival(self):
        observed = datetime(2026, 1, 28, 18, tzinfo=timezone.utc)
        quote = fed.parse_fed_quote(_contract(), DAY, observed)
        pending = _event(status="awaiting_result")
        with patch.object(fed, "_fetch_quote", side_effect=AssertionError):
            fed.add_fed_expectation(pending, quote, observed + timedelta(hours=1))
        self.assertIn("favored", pending["expectation"])
        result = dict(_event(status="reported"), change_bps=25, released_at="2026-01-28T19:00:00Z")
        fed.add_fed_expectation(result, pending, observed + timedelta(hours=2))
        self.assertEqual(result["bias"], "Neutral")


class CalendarCacheTest(unittest.TestCase):
    def test_poll_reuses_discovery_and_rechecks_near_releases(self):
        watch = ["A", "B", "C"]
        near = _event("B", date(2026, 1, 27))
        later = _event("C", date(2026, 2, 2))
        with patch.object(reports, "collect_market_events", side_effect=[
            ([near, later], {}), ([], {"B": "B unavailable"}), ([], {}),
        ]) as collect:
            first = reports._refresh({}, watch, NOW, False)
            second = reports._refresh(first, watch, NOW + timedelta(minutes=30), False)
            self.assertEqual(collect.call_args.args[0], ["B"])
            b, c = second["events"]
            self.assertTrue(b["stale"])
            self.assertFalse(c["stale"])
            self.assertEqual(c["last_verified_at"], NOW.isoformat())
            third = reports._refresh(second, watch, NOW + timedelta(hours=6), False)
            self.assertEqual(collect.call_args.args[0], watch)
            self.assertEqual(third["events"], [])  # removed from a successfully refreshed calendar

    def test_failed_or_regressing_source_preserves_last_known_result(self):
        known = dict(_event("B", NOW.date(), "reported"), outcome="EPS 1.2")
        watch = ["B"]
        with patch.object(reports, "collect_market_events", side_effect=[
            ([known], {}), ([], {"B": "B unavailable", "fed": "Fed unavailable"}),
            ([_event("B", NOW.date(), "awaiting_result")], {}),
        ]):
            first = reports._refresh({}, watch, NOW, True)
            second = reports._refresh(first, watch, NOW + timedelta(hours=1), True)
            self.assertEqual(second["as_of"], first["as_of"])
            third = reports._refresh(second, watch, NOW + timedelta(hours=2), True)
            for report in (second, third):
                self.assertTrue(report["events"][0]["stale"])
                self.assertEqual(report["events"][0]["outcome"], "EPS 1.2")
                self.assertEqual(report["events"][0]["last_verified_at"], NOW.isoformat())
                self.assertTrue(report["warnings"])

    def test_watchlist_change_invalidates_disk_cache_and_handles_failed_refresh(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MARKET_EVENT_SYMBOLS="a,A"), patch.object(
                reports, "collect_market_events", return_value=([], {})) as collect:
            path = Path(tmp)
            first = reports.get_market_event_report(path)
            self.assertEqual(first["symbols"], ["A"])
            self.assertEqual(reports.get_market_event_report(path), first)
            collect.assert_called_once()
            with patch.dict(os.environ, MARKET_EVENT_SYMBOLS="B"):
                result = reports.get_market_event_report(path)
                self.assertEqual(result["symbols"], ["B"])
                collect.side_effect = RuntimeError("simulated interrupted refresh")
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    reports.get_market_event_report(path, force=True)
                self.assertEqual(reports.get_market_event_report(path), result)
