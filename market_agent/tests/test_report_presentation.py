"""Regressions for readable dates, audience-facing forecasts, and delivery."""

import datetime as dt
import unittest
from unittest.mock import patch

from market_agent import daily_ml_forecast_report as report
from market_agent.price_watch_report import build_price_watch
from market_agent.report_dates import format_report_timestamp, format_session_date
from market_agent.report_freshness import newest_text_report, report_text_timestamp
from market_agent.telegram_delivery import split_telegram_text
from market_agent.tests.test_daily_report_output import _research_buy_row
from market_agent.tests.test_price_watch_report import _observation


class ReportPresentationTests(unittest.TestCase):
    def test_session_dates_do_not_shift_to_the_prior_day(self) -> None:
        self.assertEqual(format_session_date("2026-12-18"), "Dec 18, 2026")
        self.assertEqual(format_session_date("2026-02-30"), "unavailable")
        self.assertEqual(format_session_date(None), "unavailable")

    def test_local_dates_round_trip_through_freshness_across_dst(self) -> None:
        for utc, expected in (
            (dt.datetime(2026, 11, 12, 5, 8, tzinfo=dt.timezone.utc),
             "Nov 11, 2026 at 11:08 PM CST (UTC-06:00)"),
            (dt.datetime(2026, 7, 28, 1, 47, tzinfo=dt.timezone.utc),
             "Jul 27, 2026 at 8:47 PM CDT (UTC-05:00)"),
            (dt.datetime(2026, 11, 1, 6, 30, tzinfo=dt.timezone.utc),
             "Nov 1, 2026 at 1:30 AM CDT (UTC-05:00)"),
            (dt.datetime(2026, 11, 1, 7, 30, tzinfo=dt.timezone.utc),
             "Nov 1, 2026 at 1:30 AM CST (UTC-06:00)"),
        ):
            with self.subTest(utc=utc), patch.dict(
                "os.environ", {"MARKET_REPORT_TIMEZONE": "America/Chicago"},
            ):
                generated = format_report_timestamp(utc)
                self.assertEqual(generated, expected)
                self.assertEqual(report_text_timestamp(f"Generated: {generated}"), utc)

    def test_new_local_header_beats_old_iso_timestamp(self) -> None:
        current = "Generated: Nov 11, 2026 at 11:08 PM CST (UTC-06:00)"
        old = "Generated: 2026-11-11 05:08 UTC"
        self.assertEqual(newest_text_report([
            ("ml_forecast_rankings_latest.txt", current),
            ("ml_forecast_rankings_2026-11-11T05-08-00Z.txt", old),
        ]), current)

    def test_invalid_timezone_fails_with_configuration_name(self) -> None:
        with patch.dict("os.environ", {"MARKET_REPORT_TIMEZONE": "bad/zone"}):
            with self.assertRaisesRegex(ValueError, "MARKET_REPORT_TIMEZONE"):
                format_report_timestamp(dt.datetime.now(dt.timezone.utc))

    def test_public_watchlist_excludes_candidates_that_failed_validation(self) -> None:
        args = report.build_parser().parse_args(["--run-profile", "quick"])
        qualified = _research_buy_row()
        candidate = _research_buy_row(**{
            "Symbol": "MSFT", "Nonoverlapping Validation Samples": 5,
        })
        rendered = report.build_telegram_text([qualified, candidate], [], args)
        self.assertIn("UPSIDE WATCHLIST", rendered)
        self.assertIn("SNDK: forecast", rendered)
        self.assertNotIn("MSFT", rendered)
        self.assertNotIn("(5/8 required)", rendered)
        self.assertNotIn("RESEARCH WATCHLIST", rendered)
        self.assertNotIn("NEXT CHECK", rendered)
        full_report = report.build_market_report([qualified, candidate], [], args)
        self.assertEqual(full_report["top_buys"], ["SNDK"])
        self.assertEqual(full_report["unqualified_candidate_buys"], ["MSFT"])

    def test_capped_display_counts_all_qualified_signals(self) -> None:
        args = report.build_parser().parse_args(["--max-signal-rows", "1"])
        rows = [_research_buy_row(**{"Symbol": symbol}) for symbol in ("AAA", "BBB")]
        rendered = report.build_telegram_text(rows, [], args)
        self.assertIn("Showing 1 of 2", rendered)
        self.assertEqual(rendered.count(": forecast"), 1)

    def test_watch_pairs_closing_conditions_with_asset_specific_estimates(self) -> None:
        session = "2026-12-01"
        technical = {"trend": "Uptrend", "trend_windows": [20, 50]}
        observations = [
            _observation("SPY", as_of_session=session, shock=True, change_pct=-4.0, technical=technical),
            _observation("COMP5692-USD", as_of_session=session, report_symbol="COMP",
                         entry_watch=True, close=99.0, technical=technical),
            _observation("QQQ", as_of_session=session,
                         technical={**technical, "rsi": 30.0, "rsi_state": "Oversold"}),
        ]
        rows = [
            _research_buy_row(**{"Symbol": "SPY", "As Of Session": session, "Target Session": "2027-01-14"}),
            _research_buy_row(**{"Symbol": "COMP", "Model Call": "Sell", "As Of Session": session,
                                 "Forecast Return %": -4.5, "Target Session": "2026-12-31",
                                 "Nonoverlapping Validation Samples": 2, "Signal Tier": "Unqualified Candidate Sell"}),
            _research_buy_row(**{"Symbol": "QQQ", "Model Call": "Neutral / No Edge", "As Of Session": session,
                                 "Forecast Return %": 0.25, "Target Session": "2027-01-14"}),
        ]
        watch = build_price_watch(observations, universe_count=6, limit=5)
        args = report.build_parser().parse_args(["--horizon", "30"])
        rendered = report.build_telegram_text(rows, [], args, timings={"price_watch": watch})
        benchmark = rendered.split("SPY benchmark", 1)[1].split("\n\n", 1)[0]
        entry = rendered.split("COMP5692-USD (", 1)[1].split("\n\n", 1)[0]
        self.assertIn("close below", benchmark)
        self.assertIn("30-session model estimate +12.50% by Jan 14, 2027", benchmark)
        self.assertRegex(benchmark, r"\bqualified\b")
        self.assertIn("entry on a close above 99.50", entry)
        self.assertIn("30-session model estimate -4.50% by Dec 31, 2026", entry)
        self.assertIn("unqualified", entry)
        self.assertIn("TECHNICAL READINGS", rendered)
        self.assertIn("Uptrend", rendered)
        technical_section = rendered.split("TECHNICAL READINGS")[1].split("UPSIDE WATCHLIST")[0]
        self.assertIn("QQQ", technical_section)
        self.assertIn("30-session model estimate +0.25% by Jan 14, 2027", technical_section)
        self.assertEqual(rendered.count("30-session model estimate"), 3)
        self.assertIn("SPY: forecast +12.50%", rendered.split("UPSIDE WATCHLIST")[1])
        self.assertNotIn("DOWNSIDE WATCHLIST", rendered)

    def test_watch_keeps_closing_levels_when_estimate_is_unusable(self) -> None:
        session = "2026-08-05"
        watch = build_price_watch([_observation("SNDK", as_of_session=session)], universe_count=1, limit=1)
        args = report.build_parser().parse_args(["--horizon", "30"])
        for invalid in (
            {"Symbol": "OTHER"},
            {"As Of Session": "2026-08-04"},
            {"Forecast Return %": None},
            {"Forecast Return %": float("nan")},
            {"Target Session": session},
            {"Selected Model": "RL Policy"},
            {"Forecast Outlier": True},
        ):
            with self.subTest(invalid=invalid):
                row = _research_buy_row(**invalid)
                rendered = report.build_telegram_text([row], [], args, timings={"price_watch": watch})
                reading = rendered.split("SNDK (", 1)[1].split("\n\n", 1)[0]
                self.assertIn("breakout above 99.50", reading)
                self.assertIn("Model estimate unavailable for this close.", reading)
                self.assertNotIn("% by", reading)

        flat = _research_buy_row(**{"Model Call": "Neutral / No Edge", "Forecast Return %": 0.0})
        rendered = report.build_telegram_text([flat], [], args, timings={"price_watch": watch})
        self.assertIn("30-session model estimate +0.00% by Sep 17, 2026", rendered)

    def test_equity_and_crypto_sharing_a_display_symbol_keep_separate_closes(self) -> None:
        watch = build_price_watch([
            _observation("COMP", as_of_session="2026-08-05"),
            _observation("COMP5692-USD", as_of_session="2026-08-05", report_symbol="COMP"),
        ], universe_count=2, limit=2)
        row = _research_buy_row(**{"Symbol": "COMP", "Model Call": "Neutral / No Edge"})
        rendered = report.build_telegram_text(
            [row], [], report.build_parser().parse_args([]), timings={"price_watch": watch},
        )
        self.assertEqual(rendered.count("Model estimate unavailable for this close."), 2)
        self.assertNotIn("model estimate +12.50%", rendered)

    def test_sell_probability_is_the_complement_not_another_up_probability(self) -> None:
        row = _research_buy_row(**{
            "Model Call": "Sell", "Forecast Return %": -10.0, "Probability Up %": 18.0,
        })
        rendered = report.format_telegram_signal_row(row)
        self.assertIn("chance of no rise: 82%", rendered)
        self.assertIn("estimated error: 8.0 percentage points", rendered)
        self.assertNotIn("chance of a rise", rendered)

    def test_long_report_preserves_later_sell_sections_and_unicode(self) -> None:
        text = "BUY SIGNALS\n" + "AAPL rise\n" * 600 + "SELL / AVOID\n" + "NVDA 🧪\n" * 600
        chunks = split_telegram_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk.encode("utf-16-le")) // 2 <= 3900 for chunk in chunks))
        self.assertIn("SELL / AVOID", "".join(chunks))
        self.assertEqual("".join(split_telegram_text("🧪" * 4000)), "🧪" * 4000)

    def test_sender_sends_every_chunk_in_order_without_a_real_request(self) -> None:
        text = "Buy section\n" + "x" * 6000 + "\nSell section"
        with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "test", "TELEGRAM_CHAT_ID": "test"}), patch.object(
            report.requests, "post",
        ) as post:
            report.send_telegram(text)
        self.assertGreater(post.call_count, 1)
        sent = [call.kwargs["json"]["text"] for call in post.call_args_list]
        self.assertEqual("".join(sent), text)


if __name__ == "__main__":
    unittest.main()
