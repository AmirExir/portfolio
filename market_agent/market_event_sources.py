"""Read the Federal Reserve and Yahoo Finance calendars for live, informational alerts."""

from __future__ import annotations

from calendar import month_abbr, month_name
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
from urllib.parse import urlencode, urljoin, urlsplit
from zoneinfo import ZoneInfo

from lxml import etree, html
import requests


EASTERN = ZoneInfo("America/New_York")
FED_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
EARNINGS_CALENDAR_URL = "https://finance.yahoo.com/calendar/earnings"
Event = dict[str, str | int]
ReadPage = Callable[[str], bytes]
_SOURCE_ERRORS = (requests.RequestException, etree.LxmlError, ValueError)
_MONTHS = {name.lower(): i for names in (month_abbr, month_name) for i, name in enumerate(names) if i}
_FED_SCENARIOS = (
    "An easier policy path than investors priced in can be bullish for equities. "
    "A tighter path can be bearish. The statement and press conference can change that reading."
)
_EARNINGS_SCENARIOS = (
    "An EPS beat can be bullish and a miss can be bearish. Revenue and management guidance can outweigh EPS."
)
# Match the committee's own decision clause, excluding dissents and forward guidance.
_DECISION = re.compile(
    r"\b(?:the committee|the federal open market committee) (?:has )?decided to "
    r"(maintain|keep|lower|reduce|raise|increase) the target range for the federal funds rate\b"
    r"(?P<details>[^,;]{0,95}? percent)\b", re.I,
)
_RATE = r"(?:\d+-\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"


def _read_page(url: str) -> bytes:
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/html"}, timeout=(3, 8))
    response.raise_for_status()
    return response.content


def _element_text(element: html.HtmlElement) -> str:
    return " ".join(element.text_content().split())


def _source_error(source: str, exc: Exception) -> str:
    if isinstance(exc, requests.RequestException):
        response = getattr(exc, "response", None)
        detail = f"HTTP {response.status_code}" if response is not None else type(exc).__name__
    else:
        detail = str(exc)
    return f"{source} unavailable ({detail})."


def _fed_date(year: int, month: str, days: str) -> date | None:
    if re.search(r"notation vote|conference call|cancel", days, re.I):
        return None
    day = re.fullmatch(r"(?:\d{1,2}\s*[-–]\s*)?(\d{1,2})\*?", days)
    # Example spanning months: 'Apr/May' and '30-1'. The decision is on May 1.
    month_number = _MONTHS.get(month.rsplit("/", 1)[-1].strip().lower())
    if not day or not month_number:
        raise ValueError("unrecognized FOMC meeting date")
    return date(year, month_number, int(day[1]))


def _read_statement(page: bytes, day: date, now: datetime) -> Event | None:
    doc = html.fromstring(page)
    title = doc.xpath("//h3[normalize-space(.)='Federal Reserve issues FOMC statement']")
    stamp = doc.find_class("article__time")
    release_time = doc.find_class("releaseTime")
    if not (title and stamp and release_time) or datetime.strptime(_element_text(stamp[0]), "%B %d, %Y").date() != day:
        raise ValueError("statement identity or publication date could not be confirmed")
    release = re.search(r"\b(\d{1,2}:\d{2})\s*([ap])\.?m\.?\s+E[SD]T\b", _element_text(release_time[0]), re.I)
    if not release:
        raise ValueError("statement publication time could not be confirmed")
    clock = datetime.strptime(release[1] + release[2].upper() + 'M', "%I:%M%p").time()
    published = datetime.combine(day, clock, tzinfo=EASTERN)
    if published > now:
        return None
    for paragraph in doc.xpath('//p'):
        text = re.sub('[\u2010-\u2014\u2212]', '-', _element_text(paragraph))
        decision = _DECISION.search(text)
        if not decision:
            continue
        details = decision['details']
        target = re.search(rf"\b(?:at|to) ({_RATE}) to ({_RATE}) percent\b", details, re.I)
        if not target:
            raise ValueError("statement target range could not be confirmed")
        verb = decision[1].lower()
        action = {"maintain": "held", "keep": "held", "reduce": "cut", "lower": "cut",
                  "raise": "raised", "increase": "raised"}[verb]
        preposition = "at" if action == "held" else "to"
        result: Event = {
            "status": "reported", "released_at": published.isoformat(),
            "outcome": f"Fed {action} the target range {preposition} {target[1]} to {target[2]} percent.",
        }
        magnitude = re.search(rf"\bby ({_RATE}) (percentage points?|basis points?)\b", details, re.I)
        if action == "held":
            result["change_bps"] = 0
        elif magnitude:
            parts = magnitude[1].split('-')
            try:
                points = sum(Fraction(part) for part in parts)
            except ZeroDivisionError as exc:
                raise ValueError("invalid rate-change fraction") from exc
            bp = points * (100 if magnitude[2].lower().startswith('percentage') else 1)
            if bp.denominator == 1:
                result["change_bps"] = int(bp) * (-1 if action == 'cut' else 1)
        return result
    raise ValueError("official statement published but its rate decision could not be read")


def _statement_url(row: html.HtmlElement, day: date) -> str | None:
    path = re.compile(rf"/newsevents/pressreleases/monetary{day:%Y%m%d}[a-z]\.htm")
    for href in row.xpath(".//a[normalize-space(.)='HTML']/@href"):
        url = urljoin(FED_CALENDAR_URL, href)
        target = urlsplit(url)
        if target.scheme == "https" and target.netloc == "www.federalreserve.gov" and path.fullmatch(target.path):
            return url
    return None


def _fed_events(now: datetime, start: date, end: date, read_page: ReadPage) -> tuple[list[Event], str]:
    doc = html.fromstring(read_page(FED_CALENDAR_URL))
    events = []
    covered_years = set()
    today = now.astimezone(EASTERN).date()
    errors = []
    for header in doc.xpath('//h4'):
        match = re.fullmatch(r'(\d{4}) FOMC Meetings', _element_text(header))
        if not match or not start.year <= (year := int(match[1])) <= end.year:
            continue
        panels = header.xpath("ancestor::div[contains(concat(' ', normalize-space(@class), ' '), ' panel ')][1]")
        meetings = panels[0].find_class('fomc-meeting') if panels else []
        if meetings:
            covered_years.add(year)
        for row in meetings:
            months, days = row.find_class('fomc-meeting__month'), row.find_class('fomc-meeting__date')
            if not months or not days:
                raise ValueError("FOMC calendar missing month or day")
            day = _fed_date(year, _element_text(months[0]), _element_text(days[0]))
            if day is None or not start <= day <= end:
                continue
            event = {"event_id": f"fed:{day}", "kind": "fed", "date": day.isoformat(), "title": "FOMC rate decision",
                     "symbol": "", "status": "scheduled" if day > today else "awaiting_result", "outcome": "",
                     "date_note": "Final day of the meeting on the Federal Reserve calendar (ET).",
                     "expectation": "No verified market-implied rate expectation available.", "bias": "Uncertain",
                     "interpretation": _FED_SCENARIOS, "source": "Federal Reserve", "url": FED_CALENDAR_URL}
            url = _statement_url(row, day) if day <= today else None
            if url:
                try:
                    result = _read_statement(read_page(url), day, now)
                    if result:
                        event.update(result, url=url)
                except _SOURCE_ERRORS as exc:
                    event["url"] = url  # Readers can inspect the Fed source if interpretation failed.
                    errors.append(_source_error(f"Fed statement {day}", exc))
            events.append(event)
    if covered_years != set(range(start.year, end.year + 1)):
        errors.append("Federal Reserve calendar does not cover the full requested date window.")
    return events, " ".join(errors)


def _eps(value: str) -> Decimal | None:
    if value in {'', '-', '—', 'N/A'}:
        return None
    try:
        number = Decimal(value.replace(',', '').replace('−', '-'))
    except InvalidOperation as exc:
        raise ValueError("unrecognized EPS value") from exc
    if not number.is_finite():
        raise ValueError("nonfinite EPS value")
    return number


def _earnings_date(value: str) -> tuple[date, datetime | None]:
    # This calendar publishes US Eastern time. A missing time remains date-only.
    day_text, sep, clock = value.partition(' at ')
    day = datetime.strptime(day_text, '%B %d, %Y').date()
    if not sep:
        return day, None
    match = re.fullmatch(r'(\d{1,2})(?::(\d{2}))? ([AP]M) E[SD]T', clock, re.I)
    if not match:
        raise ValueError("unrecognized earnings calendar time")
    time = datetime.strptime(f"{match[1]}:{match[2] or '00'} {match[3]}", '%I:%M %p').time()
    return day, datetime.combine(day, time, tzinfo=EASTERN)


def _earnings_events(symbol: str, now: datetime, start: date, end: date, read_page: ReadPage) -> list[Event]:
    url = f"{EARNINGS_CALENDAR_URL}?{urlencode({'symbol': symbol})}"
    # The same public table used by yfinance.get_earnings_dates, read without its process-wide HTTP cache.
    doc = html.fromstring(read_page(url + '&offset=0&size=25'))
    fields = {'Symbol', 'Earnings Date', 'EPS Estimate', 'Reported EPS'}
    today = now.astimezone(EASTERN).date()
    for table in doc.xpath('//table'):
        columns = [_element_text(c) for c in table.xpath('.//thead/tr/th')]
        if not fields <= set(columns):
            continue
        events: dict[str, Event] = {}
        matched_symbol = False
        for row in table.xpath('.//tbody/tr'):
            values = [_element_text(c) for c in row.xpath('./td')]
            if len(columns) != len(values):
                raise ValueError("malformed earnings calendar row")
            data = dict(zip(columns, values))
            if data['Symbol'].upper() != symbol:
                continue
            matched_symbol = True
            day, scheduled = _earnings_date(data['Earnings Date'])
            if not start <= day <= end:
                continue
            estimate = _eps(data['EPS Estimate'])
            due = day < today or (day == today and (scheduled is None or scheduled <= now))
            actual = _eps(data['Reported EPS']) if due else None
            event_id = f'earnings:{symbol}:{day}'
            event = {"event_id": event_id, "kind": "earnings", "date": day.isoformat(), "title": f"{symbol} earnings",
                     "symbol": symbol, "status": 'awaiting_result' if due else 'scheduled', "url": url,
                     "source": "Yahoo Finance", "date_note": "Yahoo Finance calendar date (estimated, ET).",
                     "expectation": f"Analyst EPS estimate {estimate:f}." if estimate is not None else "EPS estimate unavailable.",
                     "outcome": "", "bias": "Uncertain", "interpretation": _EARNINGS_SCENARIOS}
            if scheduled is not None and (scheduled.hour or scheduled.minute):
                event["date_note"] = f"Yahoo Finance calendar estimate, {scheduled:%I:%M %p} ET. Timing may change."
            if estimate is not None:
                event.update(expectation_url=url, expectation_as_of=now.astimezone(timezone.utc).isoformat())
            if actual is not None:
                event.update(status='reported', outcome=f"Reported EPS {actual:f}.",
                             interpretation="An EPS estimate is needed to assess the earnings surprise.")
                if estimate is not None:
                    bias, comparison = ('Bullish', 'beat') if actual > estimate else (
                        ('Bearish', 'missed') if actual < estimate else ('Neutral', 'matched'))
                    event.update(bias=bias, outcome=f"Reported EPS {actual:f} {comparison} the estimate of {estimate:f}.",
                                 interpretation="EPS-only reading. Guidance and revenue can change the market reaction.")
            if event_id in events and events[event_id] != event:
                raise ValueError("conflicting earnings rows for one date")
            events[event_id] = event
        if not matched_symbol:
            raise ValueError("no earnings history for the requested ticker")
        return list(events.values())
    raise ValueError("earnings calendar table unavailable")


def collect_market_events(
    symbols: Sequence[str], *, now: datetime, lookahead_days: int = 14, lookback_days: int = 3,
    read_page: ReadPage = _read_page,
) -> tuple[list[Event], dict[str, str]]:
    """Fetch an inclusive ET date window. Diagnostics identify incomplete Fed or ticker coverage.

    ``now`` is the live observation time, never a historical backtest timestamp.
    Yahoo's EPS comparison is a provider observation with an estimated event date.
    A statement needs its official publication time and an unambiguous committee action.
    """
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError('now must be timezone-aware')
    if any(type(days) is not int or days < 0 for days in (lookahead_days, lookback_days)):
        raise ValueError('calendar windows must be nonnegative day counts')
    if isinstance(symbols, str):
        raise ValueError('symbols must be a sequence of ticker symbols')
    tickers = list(dict.fromkeys(s.strip().upper() for s in symbols))
    if any(not re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]{0,14}', ticker) for ticker in tickers):
        raise ValueError('invalid earnings ticker')
    today = now.astimezone(EASTERN).date()
    start, end = today - timedelta(days=lookback_days), today + timedelta(days=lookahead_days)
    failures: dict[str, str] = {}
    events = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        fed = pool.submit(_fed_events, now, start, end, read_page)
        stocks = {s: pool.submit(_earnings_events, s, now, start, end, read_page) for s in tickers}
        try:
            fed_rows, warning = fed.result()
            events.extend(fed_rows)
            if warning:
                failures['fed'] = warning
        except _SOURCE_ERRORS as exc:
            failures['fed'] = _source_error('Federal Reserve calendar', exc)
        for ticker, future in stocks.items():
            try:
                events.extend(future.result())
            except _SOURCE_ERRORS as exc:
                failures[ticker] = _source_error(f'{ticker} earnings', exc)
    return sorted(events, key=lambda e: (e['date'], e['event_id'])), failures
