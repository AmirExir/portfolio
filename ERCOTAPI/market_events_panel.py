"""Present the stock agent's event calendar in the public ERCOT dashboard."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import sqlite3
import sys
from typing import Any
from zoneinfo import ZoneInfo

import streamlit as st

if not __package__:
    # A launch from inside ERCOTAPI puts only that directory on the import path.
    repository = str(Path(__file__).resolve().parents[1])
    if repository not in sys.path:
        sys.path.append(repository)

from market_agent.market_event_report import (
    DEFAULT_DIRECTORY, LOOKAHEAD_DAYS, LOOKBACK_DAYS, get_market_event_report,
)


def _central_time(value: str) -> str:
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.tzinfo is None:
        raise ValueError("Calendar timestamps must include a time zone")
    return instant.astimezone(ZoneInfo("America/Chicago")).strftime("%b %d, %Y %I:%M %p %Z")


def _render_event(event: dict[str, Any], *, expanded: bool) -> None:
    status = {
        "scheduled": "Scheduled",
        "awaiting_result": "Awaiting result",
        "reported": "Reported",
    }[event["status"]]
    day = date.fromisoformat(event["date"]).strftime("%a, %b %d, %Y")
    label = f"{day} · {event['title']} · {status}"
    if event["status"] == "reported":
        label += f" · {event['bias']}"
    if event.get("stale"):
        label += " · Cached"
    with st.expander(label, expanded=expanded):
        last_verified = event.get("last_verified_at")
        if event.get("stale"):
            verified_text = f" Last verified {_central_time(last_verified)}." if last_verified else ""
            st.warning(f"The latest source check could not verify this event.{verified_text}")
        elif last_verified:
            st.caption(f"Source checked {_central_time(last_verified)}")
        if event.get("date_note"):
            st.caption(event["date_note"])
        if event.get("expectation"):
            st.markdown("**Expectation**")
            st.text(event["expectation"])
            if event.get("expectation_as_of"):
                st.caption(f"Estimate observed {_central_time(event['expectation_as_of'])}")
            if event.get("expectation_url") and event["expectation_url"] != event["url"]:
                st.link_button("Expectation source", event["expectation_url"])
        if event["status"] == "reported" and event.get("outcome"):
            st.markdown("**Reported outcome**")
            st.text(event["outcome"])
        st.markdown(f"**Equity interpretation · {event['bias']}**")
        st.text(event["interpretation"])
        st.link_button(event["source"], event["url"])


def render_market_events(*, force: bool = False) -> None:
    """Load the shared calendar when this view opens and show dated evidence."""
    st.subheader("Stock Market Calendar")
    try:
        with st.spinner("Checking Fed decisions and watchlist earnings…"):
            report = get_market_event_report(DEFAULT_DIRECTORY, force=force)
        if report["schema_version"] != 1:
            raise ValueError("Unknown event calendar format")
        st.caption(f"Calendar as of {_central_time(report['as_of'])} · Event dates use U.S. Eastern time.")
        st.caption(f"Monitoring the past {LOOKBACK_DAYS} days and the next {LOOKAHEAD_DAYS} days.")
        if report["symbols"]:
            st.caption("Earnings watchlist · " + ", ".join(report["symbols"]))
        warnings = report["warnings"]
        if len(warnings) > 1:
            st.warning(f"{len(warnings)} source warnings. Calendar coverage is incomplete.")
            with st.expander("Source warnings"):
                for warning in warnings:
                    st.text(warning)
        elif warnings:
            st.warning(warnings[0])
        events = report["events"]
        if not events:
            st.info("This check returned no verified events in the monitored window.")
            return
        for title, status in (
            ("Awaiting results", "awaiting_result"),
            ("Upcoming dates", "scheduled"),
            ("Recent results", "reported"),
        ):
            group = [event for event in events if event["status"] == status]
            if group:
                st.markdown(f"### {title}")
                # Show the next upcoming event, or the latest due/reported one, first.
                group.sort(key=lambda event: event["date"], reverse=status != "scheduled")
                for index, event in enumerate(group):
                    _render_event(event, expanded=index == 0)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as exc:
        st.error(f"Stock market calendar unavailable. {exc}")
