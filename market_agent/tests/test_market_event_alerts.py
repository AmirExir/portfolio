"""Exercise scheduled, point-in-time market alert delivery without network calls."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from market_agent.market_event_alerts import acknowledge_digest, claim_digest

NOW = datetime(2026, 12, 7, 15, tzinfo=timezone.utc)


def event(date: str = "2026-12-09", **updates: object) -> dict:
    return {"event_id": "fed:" + date, "date": date, "title": "FOMC decision", "status": "scheduled",
            "expectation": "Current decision probabilities unavailable.", "outcome": "", "bias": "Uncertain",
            "interpretation": "Compare the rate decision and accompanying guidance.",
            "source": "Federal Reserve", "url": "https://example.org/fomc", **updates}


class MarketAlertTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def claim(self, *events: dict, now: datetime = NOW) -> dict:
        return claim_digest(self.directory, {"as_of": now.isoformat(), "events": events}, now=now)

    def test_progresses_from_week_to_day_before_and_day_of_then_released_result(self) -> None:
        item = event(expectation="Hold is priced higher.", expectation_as_of=NOW.isoformat(),
                     expectation_url="https://example.org/contract", date_note="Calendar time is estimated.")
        for offset, expected in ((0, "Coming up"), (1, "Tomorrow"), (2, "Today")):
            now = NOW + timedelta(days=offset)
            if offset == 2:
                item["status"] = "awaiting_result"
            digest = self.claim(item, now=now)
            self.assertIn(expected, digest["text"])
            self.assertIn("https://example.org/contract", digest["text"])
            self.assertIn("Dec 07, 2026, 10:00 AM EST", digest["text"])
            self.assertIn("Calendar time is estimated.", digest["text"])
            self.assertNotIn("Reported:", digest["text"])
            acknowledge_digest(self.directory, digest["token"])
            self.assertEqual(self.claim(item, now=now + timedelta(minutes=30)), {})
        item.update(status="reported", outcome="Target range held.", bias="Neutral")
        digest = self.claim(item, now=NOW + timedelta(days=2, hours=7))
        self.assertIn("Result published", digest["text"])
        self.assertIn("Reported: Target range held.", digest["text"])
        self.assertIn("Neutral", digest["text"])
        acknowledge_digest(self.directory, digest["token"])
        acknowledge_digest(self.directory, digest["token"])
        self.assertEqual(self.claim(item, now=NOW + timedelta(days=3)), {})
        self.assertEqual(self.claim(event(), now=NOW + timedelta(days=2)), {})

    def test_parallel_poll_and_retry_without_receipt(self) -> None:
        with ThreadPoolExecutor(max_workers=2) as workers:
            digests = list(workers.map(lambda _: self.claim(event()), range(2)))
        self.assertEqual(sum(bool(digest) for digest in digests), 1)
        first = next(row for row in digests if row)
        self.assertEqual(self.claim(event(), now=NOW + timedelta(minutes=19)), {})
        retry = self.claim(event(), now=NOW + timedelta(minutes=30))
        self.assertNotEqual(first["token"], retry["token"])
        with self.assertRaisesRegex(ValueError, "expired"):
            acknowledge_digest(self.directory, first["token"])
        acknowledge_digest(self.directory, retry["token"])
        self.assertEqual(self.claim(event(), now=NOW + timedelta(minutes=60)), {})

    def test_eastern_hours_and_freshness(self) -> None:
        for early in (datetime(2026, 12, 9, 12, 59, tzinfo=timezone.utc),
                      datetime(2026, 6, 1, 11, 59, tzinfo=timezone.utc)):
            day = early.date().isoformat()
            self.assertEqual(self.claim(event(day), now=early), {})
            self.assertIn("Today", self.claim(event(day), now=early + timedelta(minutes=1))["text"])
        self.assertTrue(self.claim(event("2026-12-07", status="reported", outcome="Published"),
                                   now=NOW.replace(hour=9)))
        self.assertEqual(self.claim(event("2026-12-22"), event("2026-12-11", stale=True),
                                    event("2026-12-08", status="reported", outcome="Future release"),
                                    event("2026-12-03", status="reported", outcome="Old release")), {})
        with self.assertRaisesRegex(ValueError, "current"):
            claim_digest(self.directory, {"as_of": (NOW - timedelta(hours=2)).isoformat(), "events": [event()]},
                         now=NOW)

    def test_newly_discovered_dates_across_two_week_window(self) -> None:
        for days in (10, 14):
            day = (NOW + timedelta(days=days)).date().isoformat()
            item = event(day, expectation_as_of=NOW.isoformat(), expectation_url="https://example.org/fomc")
            digest = self.claim(item)
            self.assertIn("Coming up", digest["text"])
            self.assertEqual(digest["text"].count("https://example.org/fomc"), 1)

    def test_digest_size_preserves_undelivered_events_and_prioritizes_results(self) -> None:
        body = "Economic context " * 52
        items = [event(event_id=f"earnings:{index}", title=f"Company {index}", interpretation=body) for index in range(8)]
        result = event("2026-12-07", status="reported", outcome="Decision published")
        digests = []
        while digest := self.claim(*items, result):
            self.assertLessEqual(len(digest["text"].encode("utf-16-le")) // 2, 3900)
            digests.append(digest["text"])
            acknowledge_digest(self.directory, digest["token"])
        self.assertGreater(len(digests), 1)
        self.assertIn("Result published", digests[0].split("\n\n")[1])
        self.assertEqual(sum(part.count("Economic context ") for part in digests), 8 * 52)


if __name__ == "__main__":
    unittest.main()
