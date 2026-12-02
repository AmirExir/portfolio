# Market news and report delivery

The news brief is contextual research. It does not change a price forecast,
promote a failed validation result, authorize an allocation, or place an order.
The acknowledgement states this distinction even when an optimization request
does not request news.

## Evaluation and changes

The earlier news query requested only the 30 newest articles. In the supplied
response, several articles came from the same few minutes and included
aggregator summaries. That is a limited retrieval sample, not evidence that
the market has no significant events. The old prompt explicitly requested a
"thin" judgment and raw `publishedAt` dates. It did not require source links
or concrete event watch actions.

Telegram `/news`, `/briefing` and scheduled briefs read MarketWatch Top Stories,
BBC Business and NVIDIA Newsroom RSS on every run. They also request up to 100
relevant NewsAPI articles for context. The November 23, 2026 9:04 a.m. Central
run illustrates why both are needed. Its newest NewsAPI article was already
24 hours old, while NVIDIA's RSS item announcing its board decision was stamped
7:55 a.m. that morning. Publisher feeds and their URLs are configured in
`breaking_news_sources.py`.

The evidence filter keeps source links and publication times, excludes future,
undated, malformed and duplicate items, and displays times in `America/Chicago`.
It reserves room for the newest eligible headline and material publisher reports
before filling the brief across topics. Articles up to 36 hours old can supply
context. When every eligible article is at least 24 hours old, the model receives
an empty article list and instructions to report that a current update is unavailable.
Newer decisions take precedence over earlier speculation about the same event.

In the Streamlit news tab, **Refresh market news** queries the same publishers,
shows linked headlines and publication times, and checks for events that qualify
for a new analysis. The saved AI brief has its own publication timestamp.

### Fed decisions and earnings calendar

In the stock dashboard, open **Market Analysis → Stock Market Calendar**.
To bookmark the calendar, add `?view=market-events` to the stock dashboard URL.
It shows scheduled FOMC decisions and watchlist earnings from three calendar
days ago through fourteen days ahead. Dates use U.S. Eastern time. Set
`MARKET_EVENT_SYMBOLS` to a comma-separated list of equity tickers to override
that host's watchlist.

The half-hour n8n timer checks the Fed calendar, previously failed sources and
earnings due by tomorrow, including recent results. A full equity discovery
runs every six hours. The first poll after service startup also checks for due
alerts. A dashboard on a separate host fetches its own snapshot when opened.
**Refresh calendar** forces a full discovery. Each host stores its snapshot, source
check times and warnings in `market_agent/reports/market_events/calendar.sqlite`.
Previously verified rows retained during a failure are marked as cached.

- Fed dates and decisions come from the Federal Reserve. For an upcoming decision
  the agent matches a Kalshi Fed decision contract to the official meeting date.
  A quoted favorite requires an active contract, a majority YES bid, a bid/ask
  spread of at most five cents and positive trading volume over the past 24 hours.
  The displayed percentage is a sampled bid/ask midpoint. For a released
  decision, the agent can compare the stated basis-point change to a saved quote
  observed before publication and within 36 hours of the contract close.
  An easier surprise is labeled bullish for equities, a tighter surprise bearish,
  and a matching action neutral. Without a comparable quote, the reading is
  uncertain. Forward guidance can change the reaction.
  [Fed meeting calendar and statements](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)
  · [Kalshi public event data](https://docs.kalshi.com/api-reference/events/get-event)
- Yahoo Finance supplies estimated earnings dates, available times, analyst EPS
  estimates and reported EPS for the same ticker/date. A reported EPS beat, miss
  or match supplies the bullish, bearish or neutral earnings interpretation.
  A missing estimate leaves the interpretation uncertain. Guidance, revenue
  and the price reaction can differ from this EPS reading. Each entry links to
  its source and timestamps reflect when the agent observed the data.
  [Yahoo Finance earnings calendar](https://finance.yahoo.com/calendar/earnings)
- Telegram sends an initial reminder when an event is first seen 2–14 days ahead,
  then reminders the day before and the day of the event. Reminders are eligible
  from 8 a.m. to 9 p.m. Eastern. A released result can be sent at any hour on a
  poll within the three-day lookback. Scheduled dates alone have an uncertain
  directional reading and show conditional scenarios. Delivery receipts are kept in
  `telegram_receipts.sqlite` on the n8n host. A missing acknowledgment allows a
  retry, which can produce a duplicate if Telegram had already accepted the message.

To install on an existing n8n instance, finish active jobs, stop n8n, run the
command below and restart the service. The repair updates the calendar branch
in each current workflow version and backs up the database first. It reuses the
existing market news Telegram destination and bot credential. For a dynamically
selected news destination, supply the intended channel with `--market-event-chat-id`.
Keep the checkout and its Python environment available on the execution host.

```bash
.venv/bin/python scripts/repair_n8n_market_optimization.py --market-events-only \
  --database /path/to/n8n/database.sqlite --backup /path/to/private/before-calendar.sqlite \
  --workflow-id YOUR_EXISTING_WORKFLOW_ID --project-root /absolute/path/to/portfolio
```

### News-triggered analysis

The n8n timer checks the three publisher feeds every five minutes. It recognizes
selected actions at covered companies (such as CEO changes, mergers, bankruptcy,
earnings surprises or guidance changes) and Federal Reserve rate changes. It
considers headlines published in the past two hours. A qualifying event launches
the existing quick forecast for the affected symbols plus SPY and QQQ. A Fed
decision runs the benchmarks. Each forecast uses completed daily price sessions,
which can predate an intraday announcement. The article supplies the trigger and
source attribution. The forecast calculation continues to use its model inputs.

The poller groups related coverage, allows 30 minutes between successful runs,
and retries a failed batch once after 15 minutes while its events remain fresh.
Its lock, receipts, reports and latest completed result live under
`market_agent/reports/breaking_analysis/` on the execution host. The scheduled
full-universe archive has its own directory. Open **Market Analysis → Scheduled
outlook → Latest news-triggered market analysis** to see the article, price
sessions and result. A dashboard running on a different host keeps its own
results and evaluates the same events on **Refresh market news**. The server's
local storage must persist to retain deduplication across restarts.

To install the timer on an existing n8n host, let active jobs finish, stop n8n,
then run the following and restart the service. The project root must contain
the checkout and its `.venv` on the n8n execution host.

```bash
.venv/bin/python scripts/repair_n8n_market_optimization.py --breaking-analysis-only \
  --database /path/to/n8n/database.sqlite --backup /path/to/private/before-event-poll.sqlite \
  --workflow-id YOUR_EXISTING_WORKFLOW_ID --project-root /absolute/path/to/portfolio
```

The summary leads with material developments and explains conditional market
implications. A reported investigation and its company response must be
distinguished from proof of an allegation. Each development includes a source,
readable date and direct URL. The event watchlist identifies what to monitor
and what would change the assessment. It cannot invent probabilities, price
moves or buy/sell instructions. The channel brief contains short news items,
conditional watch actions, source links and dates. It omits retrieval counts,
provider limits, settings and workflow commentary. Each distinct claim in a
combined item needs its own supporting source. Material uncertainty stays
with the affected story; the brief must not claim exhaustive market coverage.

Retrieval diagnostics remain in the evidence node's `news_coverage` output for
operator inspection in n8n execution data. Only its readable generation time
is passed to the news model, along with the selected articles; the counts are
not supplied for publication. The news text archive uses the same audience
brief. Operators can inspect each source's status and article count, the newest
eligible and selected timestamps, and the delayed-only flag. Available sources
continue through partial failures. If every source fails, the workflow reports
an error.

The forecast Telegram summary likewise shows only forecasts passing the
existing qualification rules, with forecast dates, probabilities and error
estimates. Failed candidates, policy-only signals, holdings/allocation checks,
run settings and raw errors remain in the detailed report and JSON. A short
availability note appears if some forecasts could not be updated. This is a
presentation change; forecast calculations and qualification gates are unchanged.

The normalization node runs before the news model in both the exported
workflow and the repair helper. The existing news GitHub publication branch
is connected again. The optimization branch publishes validated Python text
without asking a language model to rewrite its ratings. Complete news and
optimization reports are split for Telegram after formatting; long reports
no longer lose the sell section to an earlier 3,900-character truncation.
All optimization profiles request five calendar years of history. This makes
the existing independent validation-window requirement attainable for more
30-session forecasts; it does not relax any validation threshold or guarantee
that a forecast qualifies.

## Configuration and installation

Local source and the JSON export do not by themselves update a running n8n
installation. The local workflow export intentionally contains no NewsAPI key;
it is gitignored, while the repair modules carry the versioned changes.

Before importing/activating the export:

1. In **News API** and **ERCOT News API**, either select an n8n HTTP Header Auth
   credential whose header is `X-Api-Key` and remove the inline header
   expression, or set `NEWS_API_KEY` in the n8n service environment if that
   deployment permits environment access from nodes. Never paste the key into
   a tracked workflow. The repair preserves an existing credential binding.
2. In **Save Optimization To GitHub** and **Save News To GitHub**, replace the
   `CONFIGURE_GITHUB_HEADER_AUTH` placeholder with a real n8n HTTP Header Auth
   credential for the existing repository. Keep secrets in n8n credentials.
3. Select existing OpenAI, Telegram and Calendar credentials as appropriate.
   Confirm intended publication destinations before activating the workflow.

For an existing installation, let active jobs finish and stop n8n. Install
only the market news update using the existing workflow ID and a new private
backup path. This updates the draft and each referenced published version
independently. Restart n8n after the command finishes.

```bash
.venv/bin/python scripts/repair_n8n_market_optimization.py --news-only \
  --database /path/to/n8n/database.sqlite \
  --backup /path/to/backups/before-breaking-news.sqlite \
  --workflow-id YOUR_EXISTING_WORKFLOW_ID
```

For a combined optimizer and news installation, supply the GitHub credential source.

```bash
.venv/bin/python scripts/repair_n8n_market_optimization.py \
  --database /path/to/n8n/database.sqlite \
  --backup /path/to/backups/market-workflow-before-repair.sqlite \
  --workflow-id YOUR_EXISTING_WORKFLOW_ID \
  --credential-source-node 'Save ERCOT To GitHub'
```

The default credential source above is appropriate only if that node already
has a working `httpHeaderAuth` binding. An alternative is a configured **Save
Optimization To GitHub** node. The export uses that alternative for offline
validation because its placeholder is deliberately unresolved. Configure
NewsAPI authentication before repairing an installation with a literal key:
repairing an inline key replaces it with the environment expression and does
not create or populate the environment variable.

For targeted offline news-export validation (no calls to external services):

```python
import json
from pathlib import Path
from market_agent.news_workflow import repair_market_news_workflow

workflow = json.loads(Path("n8n_market_telegram_calendar_combined.workflow.json").read_text())
repaired, changes = repair_market_news_workflow(workflow)
assert repaired == workflow and not changes
```

## Validation and limitations

```bash
.venv/bin/python -m unittest \
  market_agent.tests.test_n8n_workflow \
  market_agent.tests.test_news_workflow \
  market_agent.tests.test_breaking_news_workflow \
  market_agent.tests.test_news_only_database_repair \
  market_agent.tests.test_publisher_headlines \
  market_agent.tests.test_daily_report_output \
  market_agent.tests.test_report_presentation -v
```

The tests execute the actual JavaScript using Node.js VM isolation (without
browser URL globals, matching the n8n Code-node environment) and synthetic fixtures.
They cover date freshness, Chicago date rollover/DST, duplicate removal,
provider errors, preservation of an older governance event amid newer feed
items, exclusion of operational metadata from model inputs while preserving
source evidence, graph/repair idempotence, and complete long-message delivery
through the last sell row. They do not call NewsAPI, the language model, GitHub or
Telegram. Prompt assertions verify the written contract, not model obedience.

Coverage depends on when each publisher posts or updates its feed. It is
polled on request and on the existing schedule. NewsAPI contributes one page
per run, and the internal `sample_limited` flag records when its result count
exceeds that page. Each brief has a maximum of 24 selected articles.
The workflow cannot independently confirm allegations or establish complete
market coverage. Live model prose must still be checked against its links.
No historical news panel was added to forecast training.

Provider parameter reference: [NewsAPI Everything documentation](https://newsapi.org/docs/endpoints/everything).
