"""Prepare one dated market-event digest and record its successful Telegram delivery."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
LEASE = timedelta(minutes=20)
TEXT_LIMIT = 3900  # UTF-16 code units, leaving room below Telegram's 4096 limit.
_STAGES = {1: "Coming up", 2: "Tomorrow", 3: "Today", 4: "Result published"}


def _stage(event: dict[str, Any], now: datetime) -> int:
    if event.get("stale"):
        return 0
    days = (date.fromisoformat(event["date"]) - now.date()).days
    if event["status"] == "reported":
        return 4 if -3 <= days <= 0 and event["outcome"] else 0
    if event["status"] not in {"scheduled", "awaiting_result"} or not 8 <= now.hour < 21:
        return 0
    if days == 0:
        return 3
    if days == 1:
        return 2
    return 1 if 2 <= days <= 14 else 0


def _entry(event: dict[str, Any], stage: int) -> str:
    parts = [f"{_STAGES[stage]} · {event['date']} ET · {event['title']}"]
    if event.get("date_note"):
        parts.append(event["date_note"])
    if event["expectation"]:
        observed = event.get("expectation_as_of")
        label = "Expectation"
        if observed:
            timestamp = datetime.fromisoformat(observed.replace("Z", "+00:00"))
            if timestamp.utcoffset() is None:
                raise ValueError("Expectation observation time must include its UTC offset")
            label += f" (as of {timestamp.astimezone(EASTERN):%b %d, %Y, %I:%M %p %Z})"
        parts.append(f"{label}: {event['expectation']}")
        if event.get("expectation_url") and event["expectation_url"] != event["url"]:
            parts.append(f"Expectation source: {event['expectation_url']}")
    if stage == 4:
        parts.append(f"Reported: {event['outcome']}")
    parts.extend([f"{event['bias']} · {event['interpretation']}", f"{event['source']}: {event['url']}"])
    return "\n".join(parts)


@contextmanager
def _receipts(directory: Path) -> Iterator[sqlite3.Connection]:
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "telegram_receipts.sqlite", timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                event_id TEXT NOT NULL, stage INTEGER NOT NULL, token TEXT NOT NULL,
                claimed_at INTEGER NOT NULL, delivered INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(event_id, stage)
            )
        """)
        yield db


def claim_digest(directory: Path, report: dict[str, Any], *, now: datetime) -> dict[str, str]:
    """Claim due reminders and results that fit a single message, preferring released outcomes."""
    as_of = datetime.fromisoformat(report["as_of"].replace("Z", "+00:00"))
    if now.utcoffset() is None or as_of.utcoffset() is None:
        raise ValueError("Market event timestamps must include their UTC offsets")
    if not timedelta(0) <= now - as_of <= timedelta(hours=1):
        raise ValueError("A current market event refresh is required for Telegram alerts")
    local_now = now.astimezone(EASTERN)
    candidates = [(_stage(event, local_now), event) for event in report["events"]]
    candidates.sort(key=lambda pair: (-pair[0], pair[1]["date"], pair[1]["event_id"]))
    token = uuid4().hex
    text = "Market event watch"
    count = 0
    with _receipts(directory) as db:
        db.execute("DELETE FROM alerts WHERE delivered = 0 AND claimed_at <= ?", (int((now - LEASE).timestamp()),))
        for stage, event in candidates:
            if stage == 0:
                break
            known = db.execute(
                "SELECT 1 FROM alerts WHERE event_id = ? AND (stage >= ? OR delivered = 0) LIMIT 1",
                (event["event_id"], stage),
            ).fetchone()
            if known:
                continue
            section = _entry(event, stage)
            updated = text + "\n\n" + section
            if len(updated.encode("utf-16-le")) // 2 > TEXT_LIMIT:
                if not count:
                    raise ValueError(f"Market event {event['event_id']} exceeds the Telegram message limit")
                continue  # Unclaimed entries are eligible on the next poll.
            db.execute(
                "INSERT INTO alerts(event_id, stage, token, claimed_at) VALUES (?,?,?,?)",
                (event["event_id"], stage, token, int(now.timestamp())),
            )
            text = updated
            count += 1
    return {"token": token, "text": text} if count else {}


def acknowledge_digest(directory: Path, token: str) -> None:
    """Mark all entries in an accepted Telegram message as delivered; repeat acknowledgments are safe."""
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("Missing valid market alert delivery receipt")
    with _receipts(directory) as db:
        changed = db.execute("UPDATE alerts SET delivered = 1 WHERE token = ?", (token,)).rowcount
        if not changed:
            raise ValueError("Unknown or expired market alert delivery receipt")


def main() -> None:
    """Refresh and prepare alerts, or acknowledge a message accepted by Telegram."""
    from market_agent.market_event_report import DEFAULT_DIRECTORY, get_market_event_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--ack", metavar="TOKEN")
    args = parser.parse_args()
    if args.ack is not None:
        acknowledge_digest(args.directory, args.ack)
        return
    report = get_market_event_report(args.directory)
    digest = claim_digest(args.directory, report, now=datetime.now(timezone.utc))
    print(json.dumps({"digest": digest, "warnings": report["warnings"]}, allow_nan=False))


if __name__ == "__main__":
    main()
