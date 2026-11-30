from datetime import datetime, timezone
import unittest
from urllib.parse import parse_qs, urlsplit

import requests

from market_agent.market_event_sources import EASTERN, FED_CALENDAR_URL, collect_market_events


def fed_page(month: str = "July", days: str = "28-29*", links: str = "") -> bytes:
    return f"""
    <div class="panel"><div><h4><a>2026 FOMC Meetings</a></h4></div>
    <div class="row fomc-meeting"><div class="fomc-meeting__month"><strong>{month}</strong></div>
    <div class="fomc-meeting__date">{days}</div>{links}</div></div>""".encode()


def earnings_page(symbol: str, rows: list[tuple[str, str, str]]) -> bytes:
    columns = ["Symbol", "Company", "Earnings Date", "EPS Estimate", "Reported EPS", "Surprise (%)"]
    header = "".join(f"<th>{col}</th>" for col in columns)
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in (symbol, "Company", *row, "-")) +
                   "</tr>" for row in rows)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>".encode()


STATEMENT_LINK = '/newsevents/pressreleases/monetary20260729a.htm'
LINKS = (f'<a href="{STATEMENT_LINK}">HTML</a>'
         '<a href="/monetarypolicy/fomcminutes20260729.htm">HTML</a>')


def statement_html(clause: str) -> bytes:
    return f"""<h3>Federal Reserve issues FOMC statement</h3>
    <p class="article__time">July 29, 2026</p><p class="releaseTime">For release at 2:00 p.m. EDT</p>
    <p>{clause}</p><p>Two members preferred to raise the target range for the federal funds rate.</p>""".encode()


class MarketEventSourceTests(unittest.TestCase):
    def test_uses_last_day_across_months_and_handles_unrelated_calendar_item(self) -> None:
        now = datetime(2026, 4, 25, 12, tzinfo=EASTERN)
        rows, failures = collect_market_events([], now=now, read_page=lambda _: fed_page("Apr/May", "30-1*"))
        self.assertEqual(failures, {})
        self.assertEqual([(r['event_id'], r['status']) for r in rows], [('fed:2026-05-01', 'scheduled')])
        rows, failures = collect_market_events([], now=now, read_page=lambda _: fed_page("April", "28 (notation vote)"))
        self.assertEqual((rows, failures), ([], {}))

    def test_statement_needs_verified_clock_and_committee_decision(self) -> None:
        changes = [
            ("maintain", "at 4 to 4-1/4 percent", 0),
            ("lower", "by 1/2 percentage point to 3-1/2 to 3-3/4 percent", -50),
            ("raise", "by 25 basis points to 4.25 to 4.50 percent", 25),
        ]
        for verb, target, expected in changes:
            with self.subTest(verb=verb):
                def pages(url: str) -> bytes:
                    if url == FED_CALENDAR_URL:
                        return fed_page(links=LINKS)
                    self.assertTrue(url.endswith(STATEMENT_LINK))
                    return statement_html(f"The Committee decided to {verb} the target range for the federal funds rate {target}.")

                early, warnings = collect_market_events([], now=datetime(2026, 7, 29, 17, 59, tzinfo=timezone.utc), read_page=pages)
                self.assertEqual(warnings, {})
                self.assertEqual(early[0]['outcome'], '')
                self.assertNotIn('change_bps', early[0])
                rows, warnings = collect_market_events([], now=datetime(2026, 7, 29, 18, tzinfo=timezone.utc), read_page=pages)
                self.assertEqual(warnings, {})
                self.assertEqual(rows[0]['status'], 'reported')
                self.assertEqual(rows[0]['released_at'], '2026-07-29T14:00:00-04:00')
                self.assertEqual(rows[0]['change_bps'], expected)
                self.assertEqual(rows[0]['bias'], 'Uncertain')
                self.assertTrue(rows[0]['url'].endswith(STATEMENT_LINK))

    def test_unrecognized_statement_keeps_calendar_and_surfaces_failure(self) -> None:
        def pages(url: str) -> bytes:
            return fed_page(links=LINKS) if url == FED_CALENDAR_URL else statement_html("A member preferred to lower rates.")

        rows, warnings = collect_market_events([], now=datetime(2026, 7, 30, tzinfo=EASTERN), read_page=pages)
        self.assertEqual(rows[0]['status'], 'awaiting_result')
        self.assertFalse(rows[0]['outcome'])
        self.assertIn('could not be read', warnings['fed'])

    def test_calendar_cannot_follow_unrelated_embedded_links(self) -> None:
        def pages(url: str) -> bytes:
            self.assertEqual(url, FED_CALENDAR_URL)
            return fed_page(links=f'<a href="https://example.com{STATEMENT_LINK}">HTML</a>')

        rows, warnings = collect_market_events([], now=datetime(2026, 7, 30, tzinfo=EASTERN), read_page=pages)
        self.assertEqual(rows[0]['status'], 'awaiting_result')

    def test_earnings_calendar_estimates_pending_and_released(self) -> None:
        fixtures = {
            'BEAT': ('July 29, 2026 at 7 AM EDT', '-1.05', '-0.75'),
            'MISS': ('July 28, 2026', '0', '-0.2'),
            'INLINE': ('July 28, 2026', '0', '0'),
            'UNKNOWN': ('July 28, 2026', '-', '0.17'),
            'DUE': ('July 28, 2026', '1.25', '-'),
            'LATER': ('July 29, 2026 at 4 PM EDT', '1.1', '9.9'),
            'OUTSIDE': ('July 5, 2026', '-', '-'),
        }

        def pages(url: str) -> bytes:
            if url == FED_CALENDAR_URL:
                return fed_page()
            symbol = parse_qs(urlsplit(url).query)['symbol'][0]
            return earnings_page(symbol, [fixtures[symbol]])

        rows, warnings = collect_market_events(list(fixtures), now=datetime(2026, 7, 29, 15, tzinfo=EASTERN), read_page=pages)
        by_stock = {r['symbol']: r for r in rows if r['kind'] == 'earnings'}
        self.assertEqual(warnings, {})
        self.assertNotIn('OUTSIDE', by_stock)
        self.assertEqual(by_stock['BEAT']['bias'], 'Bullish')
        self.assertEqual(by_stock['MISS']['bias'], 'Bearish')
        self.assertEqual(by_stock['INLINE']['bias'], 'Neutral')
        self.assertEqual(by_stock['UNKNOWN']['bias'], 'Uncertain')
        self.assertEqual(by_stock['DUE']['status'], 'awaiting_result')
        self.assertEqual(by_stock['LATER']['status'], 'scheduled')
        self.assertEqual(by_stock['LATER']['outcome'], '')
        self.assertIn('PM ET', by_stock['LATER']['date_note'])
        self.assertIn('1.1', by_stock['LATER']['expectation'])
        self.assertNotIn('9.9', str(by_stock['LATER']))

    def test_partial_outage_and_unrecognized_provider_schema(self) -> None:
        def pages(url: str) -> bytes:
            if url == FED_CALENDAR_URL:
                return b'<html>outage</html>'
            symbol = parse_qs(urlsplit(url).query)['symbol'][0]
            if symbol == 'DOWN':
                raise requests.Timeout()
            return earnings_page(symbol, [('July 29, 2026 at 7 AM EDT', '1', '1.1')])

        rows, warnings = collect_market_events(['down', 'ok', 'OK'], now=datetime(2026, 7, 29, 18, tzinfo=EASTERN), read_page=pages)
        self.assertEqual(list(r['symbol'] for r in rows), ['OK'])
        self.assertEqual(set(warnings), {'DOWN', 'fed'})


if __name__ == '__main__':
    unittest.main()
