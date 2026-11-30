"""Match a public prediction-market quote to an official scheduled Fed decision."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo

import requests

SERIES = "KXFEDDECISION"
API = "https://external-api.kalshi.com/trade-api/v2/events"
MARKET_TIME = ZoneInfo("America/New_York")
# Each contract resolves on the change in the target rate, in basis points.
_BUCKETS = {
    "H0": ("no change", 0, 0), "H25": ("a 25 bp hike", 25, 25),
    "C25": ("a 25 bp cut", -25, -25), "H26": ("a hike larger than 25 bp", 26, None),
    "C26": ("a cut larger than 25 bp", None, -26),
}


def _event_ticker(day: date) -> str:
    return f"{SERIES}-{day:%y}{day:%b}".upper()


def _timestamp(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError("Missing exchange timestamp offset")
    return timestamp


def _number(value: str) -> Decimal:
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError("Invalid exchange quote")
    return number


def parse_fed_quote(payload: dict, day: date, now: datetime) -> dict | None:
    """Return an actively bid majority outcome for this meeting, if one exists."""
    ticker = _event_ticker(day)
    event = payload["event"]
    if (event.get("series_ticker") != SERIES or event.get("event_ticker") != ticker
            or event.get("mutually_exclusive") is not True
            or _timestamp(event["strike_date"]).astimezone(MARKET_TIME).date() != day):
        return None

    favorites = []
    for market in event["markets"]:
        if market.get("event_ticker") != ticker or market.get("status") != "active" or market.get("result"):
            continue
        close = _timestamp(market["close_time"])
        if close <= now or close.astimezone(MARKET_TIME).date() != day:
            continue
        bid, ask = (_number(market[key]) for key in ("yes_bid_dollars", "yes_ask_dollars"))
        if not Decimal("0.5") < bid <= ask < 1 or ask - bid > Decimal("0.05"):
            continue
        if _number(market["volume_24h_fp"]) <= 0:
            continue
        contract = market["ticker"]
        if not contract.startswith(ticker + "-") or contract[len(ticker) + 1:] not in _BUCKETS:
            return None
        bucket = contract[len(ticker) + 1:]
        label = _BUCKETS[bucket][0]
        midpoint = (bid + ask) * 50
        favorites.append({
            "expectation": f"Kalshi traders favor {label} (YES bid/ask midpoint {midpoint:.1f}%).",
            "expectation_url": f"https://kalshi.com/markets/kxfeddecision/fed-meeting/{ticker.lower()}",
            "expectation_as_of": now.isoformat(),
            "quote_close": close.isoformat(),
            "expected_bucket": bucket,
        })
    return favorites[0] if len(favorites) == 1 else None


def _fetch_quote(day: date) -> dict | None:
    response = requests.get(f"{API}/{_event_ticker(day)}", params={"with_nested_markets": "true"}, timeout=8)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return parse_fed_quote(response.json(), day, datetime.now(timezone.utc))


def add_fed_expectation(event: dict[str, Any], previous: dict, now: datetime) -> str:
    """Attach market expectations and interpret an official result against a saved quote."""
    day = date.fromisoformat(event["date"])
    has_prior = previous.get("expected_bucket") in _BUCKETS
    market_closed = has_prior and now >= _timestamp(previous["quote_close"])
    if event["status"] != "reported" and not market_closed and day >= now.astimezone(MARKET_TIME).date():
        try:
            quote = _fetch_quote(day)
        except (requests.RequestException, KeyError, TypeError, ValueError, InvalidOperation):
            return "Kalshi quotes unavailable for this Fed meeting."
        if quote:
            event.update(quote)
            return ""
    if not has_prior or (event["status"] != "reported" and not market_closed):
        return ""
    # Only the earlier poll could capture a price before the decision.
    quote_time = _timestamp(previous["expectation_as_of"])
    close_time = _timestamp(previous["quote_close"])
    release = event.get("released_at")
    cutoff = _timestamp(release) if release else datetime.combine(day, time.min, MARKET_TIME)
    if event["status"] == "reported" and quote_time >= cutoff:
        return ""
    if quote_time >= min(now, close_time) or close_time.astimezone(MARKET_TIME).date() != day:
        return ""
    for key in ("expectation", "expectation_url", "expectation_as_of", "quote_close", "expected_bucket"):
        event[key] = previous[key]
    event["expectation"] = previous["expectation"].replace("Kalshi traders favor ", "Kalshi traders favored ")
    action = event.get("change_bps")
    if type(action) is not int or close_time - quote_time > timedelta(hours=36):
        return ""
    _, minimum, maximum = _BUCKETS[event["expected_bucket"]]
    if maximum is not None and action > maximum:
        bias, reason = "Bearish", "Tighter than the sampled market expectation. Higher rates can weigh on equity valuations."
    elif minimum is not None and action < minimum:
        bias, reason = "Bullish", "Easier than the sampled market expectation. Lower rates can support equity valuations."
    else:
        bias, reason = "Neutral", "The rate action matched the sampled market expectation. The statement and press conference can still move equities."
    event.update(bias=bias, interpretation=reason)
    return ""
