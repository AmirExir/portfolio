"""Shared calendar snapshot for the stock dashboard and scheduled market alerts."""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

from market_agent.agent.universe import DEFAULT_EQUITY_SYMBOLS
from market_agent.fed_expectations import MARKET_TIME, add_fed_expectation
from market_agent.market_event_sources import collect_market_events

DEFAULT_DIRECTORY = Path(__file__).resolve().parent / "reports" / "market_events"
CACHE_TTL = timedelta(minutes=25)
DISCOVERY_INTERVAL = timedelta(hours=6)
LOOKBACK_DAYS, LOOKAHEAD_DAYS = 3, 14


def _symbols() -> list[str]:
    setting = os.getenv("MARKET_EVENT_SYMBOLS")
    if setting is None:
        return list(DEFAULT_EQUITY_SYMBOLS)
    symbols = [token.strip().upper() for token in setting.split(",")]
    if any(not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", symbol) for symbol in symbols):
        raise ValueError("MARKET_EVENT_SYMBOLS must be a comma-separated list of equity tickers.")
    return list(dict.fromkeys(symbols))


def _elapsed(now: datetime, timestamp: str | None) -> timedelta:
    return now - datetime.fromisoformat(timestamp) if timestamp else timedelta.max


def _refresh(previous: dict, symbols: list[str], now: datetime, force: bool) -> dict[str, Any]:
    today = now.astimezone(MARKET_TIME).date()
    stamp = now.isoformat()
    old = {}
    for row in previous.get("events", []):
        days = (date.fromisoformat(row["date"]) - today).days
        if -LOOKBACK_DAYS <= days <= LOOKAHEAD_DAYS and (row["kind"] == "fed" or row["symbol"] in symbols):
            old[row["event_id"]] = row
    discover = force or symbols != previous.get("symbols") or _elapsed(now, previous.get("last_discovery")) >= DISCOVERY_INTERVAL
    if discover:
        requested = symbols
    else:
        # Recheck today's, yesterday's and other imminent releases even when a
        # broad calendar discovery is still fresh. Retry missing coverage too.
        due = {row["symbol"] for row in old.values() if row["kind"] == "earnings"
               and date.fromisoformat(row["date"]) <= today + timedelta(days=1)}
        requested = [s for s in symbols if s in due or s in previous["source_failures"]]

    events, failures = collect_market_events(requested, now=now, lookahead_days=LOOKAHEAD_DAYS, lookback_days=LOOKBACK_DAYS)
    by_id = {}
    warnings = []
    checked = {"fed", *requested}
    for event in events:
        key = event["event_id"]
        prior = old.get(key, {})
        source = event["symbol"] or "fed"
        if source in failures and prior:
            by_id[key] = dict(prior, stale=True)
            continue
        if prior.get("status") == "reported" and event["status"] != "reported":
            failures.setdefault(source, f"{event['title']} result missing from the latest source check.")
            by_id[key] = dict(prior, stale=True)
            continue
        if event["kind"] == "fed" and source not in failures:
            warning = add_fed_expectation(event, prior, now)
            if warning:
                warnings.append(warning)
        by_id[key] = dict(event, last_verified_at=prior.get("last_verified_at") if source in failures else stamp,
                          stale=source in failures)
    for key, prior in old.items():
        source = prior["symbol"] or "fed"
        if key not in by_id and (source not in checked or source in failures):
            by_id[key] = dict(prior, stale=source in failures or prior["stale"])
    warnings.extend(failures.values())
    all_failed = checked <= failures.keys() and len(checked) == 1 + len(symbols)
    return {
        "schema_version": 1, "as_of": previous.get("as_of", stamp) if all_failed else stamp,
        "checked_at": stamp, "last_discovery": stamp if discover else previous["last_discovery"],
        "symbols": symbols, "source_failures": failures, "warnings": list(dict.fromkeys(warnings)),
        "events": sorted(by_id.values(), key=lambda e: (e["date"], e["title"])),
    }


def get_market_event_report(directory: Path = DEFAULT_DIRECTORY, *, force: bool = False) -> dict[str, Any]:
    """Read or refresh the common snapshot. A manual refresh rescans the equity watchlist."""
    directory.mkdir(parents=True, exist_ok=True)
    symbols = _symbols()
    with closing(sqlite3.connect(directory / "calendar.sqlite", timeout=120)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY CHECK(id = 1), report TEXT NOT NULL)")
        query = "SELECT report FROM snapshot WHERE id = 1"
        first = db.execute(query).fetchone()
        # Re-read under the write lock: another process may have just refreshed
        # this calendar while we waited. SQLite releases the lock on process exit.
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(query).fetchone()
        now = datetime.now(timezone.utc)
        previous = json.loads(row[0]) if row else {}
        if previous and previous.get("schema_version") != 1:
            raise ValueError("Unrecognized calendar snapshot format.")
        if previous and previous["symbols"] == symbols:
            checked = datetime.fromisoformat(previous["checked_at"])
            if (not force or first != row) and timedelta(0) <= now - checked < CACHE_TTL:
                return previous
        report = _refresh(previous, symbols, now, force)
        db.execute("INSERT OR REPLACE INTO snapshot (id, report) VALUES (1, ?)", (
            json.dumps(report, ensure_ascii=False, allow_nan=False),
        ))
        return report
