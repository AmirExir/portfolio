# Daily ML Forecast Rankings to Telegram with n8n

## Chat commands and report titles

The user-facing report is **Market Outlook & Trade Watchlist**. The Telegram
bot accepts the commands below as typed text or private-chat keyboard buttons.

| Request | Slash command | Result |
| --- | --- | --- |
| Run market analysis | `/analysis` | Price forecasts, qualified signals and research watchlists |
| Run full market briefing | `/briefing` | Market news plus the outlook/watchlist report |
| Market news | `/news` | News and conditional event watch actions |
| ERCOT news | `/ercot_news` | Texas grid news and ERCOT updates |
| ERCOT load forecast | `/ercot_load` | ERCOT load/demand forecast report |
| Market help | `/market` or `/help` | Available choices and examples; no analysis run |

`/start` and `/menu` also show help. Users can add symbols and supported time
horizons, for example `Run market analysis for NVDA, MSFT next week` or
`/analysis NVDA next week`. Legacy requests such as `Run market optimization`
remain accepted. Internal workflow node names, output paths and CLI flags
retain their historical names for compatibility.

The private-chat reply keyboard remains available after acknowledgements and
direct replies. It is not attached to channel or group messages. The help
branch bypasses analysis, news retrieval, calendar creation and publication.
The normal analysis and briefing publication behavior is unchanged.

ERCOT load forecasts also post to the existing `@ERCOTNEWS` channel and
accompany its existing twice-daily news schedule at **6:00 AM and 3:00 PM
Central**. The **ERCOT news** button
uses the existing news route. **ERCOT load forecast**, `/ercot_load`, and
explicit requests such as `Show me the ERCOT demand forecast` select the
load-forecast route. Engineering questions about forecast methods or
requirements continue through the existing ERCOT question-answering route.
The keyboard also appears on private-chat ERCOT acknowledgements.
Manual ERCOT news requests reply directly; scheduled news updates post new
items to the channel under the existing deduplication rules.

After installing the repaired workflow, register the native Telegram `/`
command suggestions using the same bot's credential:

```bash
.venv/bin/python scripts/configure_market_telegram_commands.py \
  --backup /path/to/private/backups/telegram-commands-before.json
```

The script reads `TELEGRAM_BOT_TOKEN` from the environment, updates only
private-chat command suggestions, preserves unrelated default/private
commands, saves the prior menus before any change, and verifies the result.
It does not send messages. Do not save the token in a tracked file or command
argument. Registering suggestions alone does not install the command routes;
run the workflow repair first.

## Workflow setup

Use this with your existing n8n workflow:

`Schedule Trigger -> News API -> Build Publisher Feed Requests -> Read Market Publisher Feeds -> Combine Market News Sources -> Build Market News Digest -> Message Model For News -> publication payloads`

and:

`Message a model -> Code -> Telegram`

The ML forecast step can run from the same Schedule Trigger as a parallel branch.
See [Market news and report delivery](NEWS_WORKFLOW.md) for the news evidence
contract, credential setup, complete-message splitting and activation steps,
and [Response evaluation](RESPONSE_EVALUATION.md) for the independent audit.

## Option A: n8n sends the message

1. Add a **Schedule Trigger** node.
2. Add an **Execute Command** node named **ML Forecast Rankings**:

```bash
cd /Users/amirexir/Documents/GitHub/portfolio && /usr/bin/caffeinate -i .venv/bin/python market_agent/daily_ml_forecast_report.py --run-profile overnight
```

3. Connect the Execute Command node to your existing **Telegram Send Message** node.
4. Set the Telegram message text to the Execute Command stdout, usually:

```text
{{$json.stdout}}
```

The script also writes:

- local-only `market_agent/reports/ml_forecast_rankings_latest.txt`
- local-only `market_agent/reports/ml_forecast_rankings_latest.json`
- local-only `market_agent/reports/ml_forecast_rankings_cache_*.json`
- timestamped `.json` report files in `market_agent/reports/`
- timestamped `.txt` recommendation summaries in `market_agent/reports/optimization_summaries/`

The Streamlit website reads the newest timestamped report first, so the scheduled workflow should publish timestamped files instead of overwriting `ml_forecast_rankings_latest.*`. The `latest.*` files are kept only as local convenience files because rewriting a tracked file on every scheduled run creates recurring Git conflicts.

## Add it to the existing workflow

Recommended node layout:

```text
Schedule Trigger
├─ News API -> publisher RSS reads -> Combine Market News Sources
│              └─ Build Market News Digest -> Message Model For News
│                                          ├-> complete text -> Telegram splitters
│                                          └-> news GitHub payload -> GitHub
└─ ML Forecast Rankings -> Validate Optimization Output
                         ├-> deterministic publication adapter -> Telegram
                         ├-> validated text GitHub payload -> GitHub
                         └-> raw JSON GitHub payload -> GitHub
```

The validation step stops the branch when command stdout is blank or
malformed, the run is incomplete, or required report metadata is missing.
A completed run with zero forecast rows can publish a price-only report if
its fresh closing observations validate and its message explicitly says the
forecast is unavailable. A run with neither type of evidence stops. Existing
installations need the updated validator for price-only delivery. The checked repair utility
adds this guard, publishes deterministic validated report text instead of
trusting free-form model output, replaces the optimization language-model node
with a deterministic publication adapter, reconnects both timestamped
publishers, moves them to `main`, and reuses an existing n8n HTTP-header
credential without copying secret values:

```bash
python3 scripts/repair_n8n_market_optimization.py \
  --database /path/to/.n8n/database.sqlite \
  --backup /path/to/database.sqlite.market-optimizer-backup \
  --workflow-id YOUR_WORKFLOW_ID
```

Stop n8n before running the repair, then start it again. The utility updates
the draft plus the active/published workflow versions and refuses to overwrite
an existing backup.

For the forecast **Telegram Code** node, use:

```javascript
return [
  {
    json: {
      text: $json.stdout,
    },
  },
];
```

Then set your Telegram message body to:

```text
={{ String($json.text ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;') }}
```

Set the Telegram node parse mode to `HTML`. Optimization notification nodes
should use `Continue (using error output)` so a Telegram outage cannot prevent
the validated text and JSON reports from being published.

For the forecast **Stock Market Code** node, if you are using `--json-only`, use this command:

```bash
cd /Users/amirexir/Documents/GitHub/portfolio && /usr/bin/caffeinate -i .venv/bin/python market_agent/daily_ml_forecast_report.py --run-profile overnight --json-only
```

Then parse it in a Code node:

```javascript
const report = JSON.parse($json.stdout);
return [
  {
    json: {
      path: report.paths.txt,
      content: report.telegram_text,
      contentBase64: Buffer.from(report.telegram_text, "utf8").toString("base64"),
      jsonPath: report.paths.json,
      jsonContent: Buffer.from(JSON.stringify(report, null, 2), "utf8").toString("base64"),
    },
  },
];
```

Use the same GitHub upload/update logic already in your **Stock Market** branch, but with `path` set to:

```text
market_agent/reports/optimization_summaries/ml_forecast_rankings_<timestamp>.txt
market_agent/reports/ml_forecast_rankings_<timestamp>.json
```

If the **Stock Market** node is a GitHub `PUT /contents` HTTP request, send `contentBase64` as the GitHub `content` value.

## Option B: script sends directly to Telegram

Set these environment variables in n8n if you want the script to post directly to Telegram:

```bash
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

Then run:

```bash
cd /Users/amirexir/Documents/GitHub/portfolio && /usr/bin/caffeinate -i .venv/bin/python market_agent/daily_ml_forecast_report.py --run-profile overnight --send-telegram
```

The nightly workflow uses the bounded `overnight` profile by default. It runs
one optimized 30-session pass with five calendar years of requested history,
uses adaptive sequence research only where independent prior evaluations
support it, and omits the duplicate one-session universe. It stops accepting
ranking work at 210 minutes, reserves 30 minutes for ledger/report
finalization, and requires publication by 240 minutes. This leaves another 30
minutes before n8n's 270-minute external ceiling. A native model call cannot
be hard-cancelled mid-fit; the runner checks immediately after it returns and
fails closed without publishing if the ranking or publication cutoff was
crossed. The fast `scheduled` profile remains available for manual fallbacks
with fixed settings, sequence models off, and no nested search.
All profiles now default to five calendar years of requested history; the
former quick-run lookback could not supply enough non-overlapping validation
windows for the default 30-session horizon. Explicit CLI history overrides
remain available, and the qualification thresholds remain unchanged.
The deadline is one absolute workflow clock shared by the main pass, every
requested short-horizon pass, and finalization. Every requested subrun must
return the literal `run_complete: true`. Report, latest, policy-state, and
append-only ledger changes are built in a staging directory and rolled back as
a unit if publication misses its cutoff; per-model/data caches are the only
artifacts retained from an incomplete ranking run. n8n independently requires
the same literal completion value before GitHub or Telegram publication.
`Best Validation` is a pre-registered live champion order: fixed non-RL
Ensemble, Ridge, Random Forest, Gradient Boosting, then XGBoost. It is not a
same-run winner chosen after inspecting the current holdout.
RL is disabled in the overnight profile by default because it is non-actionable
shadow diagnostics; it can still be requested explicitly and remains excluded
from champion selection, ensemble weights, reliability, published allocations,
and orders.

The forecast horizon is point-to-point. A positive 30-session forecast does
not claim that price should rise immediately or monotonically. The append-only
outcome ledger records maximum adverse and favorable excursion so a forecast
that first falls sharply and later recovers is evaluated as that full path, not
just by its final sign.

## Closing-price alerts and levels to watch

The scheduled report, Telegram message, and Market Analysis dashboard show
the closing-price watch even when neither side has a qualified model forecast.
SPY supplies the benchmark when it is in the requested universe and has
sufficient data. Each symbol needs 22 consecutive, finite, positive closes
ending on its latest completed session. Equities use the US trading calendar
and crypto uses UTC days. A missing latest close excludes the symbol from this
watch even if the forecast allows a session of lag. Coverage is shown in the
message.

| Watch | Rule at the completed close | Level to monitor |
| --- | --- | --- |
| Exit or avoid | Loss reaches the larger of 2% or twice the sample standard deviation of the preceding 20 one-session percentage returns, or the close falls below the preceding 20 closing prices. | A break of the prior closing low warrants an exit review for an existing holding. That same low becomes a recovery level. |
| Possible entry | The close is within 2% of the highest of the latest 20 closes, the five-session return is positive, and neither downside rule fires. | A close above the preceding 20-session high confirms a breakout. A later close back below that level invalidates it. |

Levels are in the symbol's quoted price units. The breakout, breakdown, and
volatility tests for today's close all use earlier sessions. Pending triggers for
the next close use the 20 sessions ending today, so an old extreme rolling out
of the window cannot leave an obsolete trigger in the message. A recovery or
invalidation level references the actual level already crossed. Changes in provider price history,
including corporate-action adjustments, can change the levels. These are
descriptive screening rules with no measured win rate. A level refers to a
completed close, so an intraday crossing can reverse before the report runs.
The watch has no position-sizing or order-placement role.

The message shows five symbols per side by default. A positive
`--max-signal-rows` sets the display cap. The JSON field
`price_watch.observations` and the dashboard's symbol table include every
usable observation. Reports created before this feature retain their original
forecast data.

In scheduled outlooks and on-demand Telegram analysis, the first mention of
each symbol in the price watch or technical readings includes its model's
signed return estimate from that close, the forecast horizon, and the asset's
target date. A negative estimate means a projected loss at the target close.
Estimated error, when available, is shown separately in percentage points.
An estimate labeled **unqualified** did not pass the rules for the upside or
downside forecast watchlist. Closing levels still appear when a matching
price estimate is unavailable.

Each Telegram block starts with the trend at the completed close, followed by
the model's estimated move to the target close. They can point in opposite
directions. For example, the [archived Dec 19 outlook](reports/optimization_summaries/ml_forecast_rankings_2026-12-19T11-33-16Z.txt)
put XLK's estimate and trend in separate sections. Rendering its [saved data](reports/ml_forecast_rankings_2026-12-19T11-33-16Z.json)
locally gives this historical example.

```text
XLK · Technical ↓ DOWN
  Model ↑ UP +1.53% · unqualified
  Target Feb 3, 2027 · 30 sessions
  Est. error 8.3 pp · Ensemble
  Dec 18, 2026 close 168.27 (+1.69%)
  SMA 20/50/200 · RSI(14) 56.3 (neutral)
  Support 162.38 · Resistance 174.36
  Above prior 20-session closing high 167.09
  Breakout fails on a close below 167.09
```

A flat estimate requires an actual zero return. A missing or ambiguous
symbol and session match leaves the estimate unavailable. The ranked
watchlists retain reliability and the model probability of a rise or, for a
negative forecast, of no rise. A shared price provider appears once above
the blocks. Ticker-specific provider aliases and cache fallback notes stay
with the affected symbol.

The generator produces plain text. The Python sender and the n8n splitter
prefer blank lines between blocks, with fallbacks for oversized blocks.
The n8n Telegram expression escapes HTML once after splitting. Existing
n8n installations keep their installed splitter until the workflow is updated.

### Technical readings in Telegram

The report gives the benchmark, displayed watch and forecast symbols, newly
confirmed double tops and bottoms, and the most extreme oversold and overbought
symbols a dated chart reading. Requests
for up to five symbols show each symbol with usable prices. The counts cover
all measured symbols. The JSON stores each symbol's readings under
`price_watch.observations[].technical`.

- **Trend** compares the close and the short simple moving average against the
  longer average (20 and 50 sessions by default). When a longer 200-session
  average is available, the long average must also confirm the direction.
  Mixed covers ties and conflicting conditions. The report names detected setups such
  as a recent crossover, pullback in an uptrend, or rebound from a 60-session low.
- **Double tops and bottoms** require two confirmed peaks or troughs 5–30 sessions
  apart and within 2% of one another. The intervening confirmed swing must
  have at least 3% depth. Its closing price is the neckline. The shape appears
  on the first close through the neckline within ten sessions of the second
  turn. A double top breaks downward and a double bottom breaks upward.
- **RSI(14)** uses simple mean gains and losses over 14 close-to-close changes.
  The scanner labels values below 35 oversold and above 70 overbought. A flat
  window reads 50. Entry and exit alerts use their existing price triggers.
- **Support and resistance** use the nearest confirmed swing low below and swing
  high above the last close. A pivot must be strictly lower or higher than the
  two closes on each side, within the latest 60 consecutive completed sessions.
  Either side can be unconfirmed. The separate 20-session range still governs
  the existing entry and exit watches.

The agent recalculates these readings after filtering incomplete and stale
bars, including when it reuses a cached forecast. A gap shortens the usable
history and can make the trend unavailable.

### Dashboard controls and saved results

In **Market Analysis**, open **Scheduled outlook** for the latest publication
or choose an earlier timestamp under **Previous scheduled reports**. **Universe
rankings** and **Symbol forecast** open saved results when available. Each view
identifies the run that produced its results. A saved forecast can have a past
target date. A completed symbol run also saves its **Previous forecast accuracy**
table when a walk-forward test produced predictions. The table reopens for
the same model, settings, price history and market context.
Interactive runs are saved on the app server's local disk. When
that storage is replaced, published reports in the repository remain available.

Use **Run** to calculate with the current settings and reuse eligible model fits.
Use **Rebuild** to request a fresh fit. The shared **Forecast settings** panel
defaults to automatic tuning and also provides manual controls. A pattern scan
has its own run button and moving-average windows in **Most Common Patterns**.
The symbol selection is shared by the rankings, patterns and stock heatmap.
The dashboard and scheduled reports include Nebius Group (NBIS), CoreWeave
(CRWV) and IREN Limited (IREN) by default. The portfolio groups these stocks
under Technology and applies the AI Infrastructure cluster limit to their
combined exposure. The shadow policy uses XLK as their sector benchmark.
Account access and order management are in **Portfolio Balance**. Position
sizing and automatic paper trading are beside the selected symbol's trade controls.

### Reading returns on the dashboard

Red shows a loss, green shows a gain, and gray marks an unchanged price.
A deeper shade means a larger move. The stock, ETF and crypto heatmaps use
the same fixed color scale for the same timeframe, so removing a ticker cannot
change what another ticker's color means. The one-day scale reaches its
darkest shades at −15% and +15%. Moves beyond those limits retain their full
signed percentages on hover and in the accompanying table.

Every dashboard heatmap uses USD market capitalization for tile area.

| Instruments | How tile area is determined |
| --- | --- |
| Stocks | Reported equity market cap from Yahoo Finance, with a Nasdaq screener fallback. |
| ETFs and commodity trusts | Shares outstanding in the listed fund or trust multiplied by its displayed USD price. Most share counts are daily. Vanguard reports VOO’s ETF share class monthly, and USO’s count comes from its latest quarterly or annual SEC filing. Creations, redemptions and splits after the reported date can affect the estimate. |
| Crypto watchlist | Circulating USD market cap from CoinGecko or CoinMarketCap, matched by provider asset ID. TON Community can also use GeckoTerminal’s verified market cap for its Ethereum contract. Yahoo Finance supplies reported caps when available for missing coins. |

The by-symbol table includes the cap, its source, the size-input date when
available and the percentage of the displayed chart each tile occupies.
GeckoTerminal supplies a current snapshot. Its date is labeled as the retrieval
time because the provider does not timestamp the cap itself.
Symbols without a return or usable cap appear in the table. If no measured
symbols have caps, the dashboard shows the table and explains why it cannot
draw a proportional chart. A very small asset can occupy less than a screen
pixel. Use the table to find its price, return and exact weight.

The selected-universe heatmap initially shows up to 43 stocks and ETFs.
**Show all** includes the rest of the selection. The crypto heatmap has a
separate, fixed watchlist. Its TON-USD observation tracks TON Community.
Small weighted tiles prioritize the ticker. Hovering reveals the observed
price and return. For equities and ETFs, 1D compares the current regular-session
price (or the latest expected session close) with the previous trading session's close. Crypto uses the
current UTC day and its previous UTC daily close. The table and hover show
the price observation time. During trading, the dashboard accepts quotes up
to 20 minutes old. If an equity daily close is pending, the regular-market
quote must be stamped at the scheduled close or within 15 minutes afterward.
The session calendar includes weekends, exchange holidays and scheduled
early closes. If Yahoo omits a U.S. equity's comparison close on the 1D view,
the dashboard checks Nasdaq historical prices for that trading date and names
the recovered symbols below the chart heading. For a missing previous UTC
daily close on the crypto 1D view, the last minute of that UTC day can supply
the comparison price. Missing
endpoints leave the percentage unavailable. Running a symbol forecast uses
separate data and caches. **Refresh heatmap prices** checks the prices again.
[NYSE trading hours](https://www.nyse.com/trade/hours-calendars)

The pattern chart uses the same convention for the average 20-session return.
Bar length gives the number of matching symbols. The heatmap's caption gives
its price dates and area weighting. A missing price endpoint appears as
unavailable in the table.

## Useful arguments

```bash
--horizon 30
--run-profile overnight
--history-days 1825
--primary-model "Best Validation"
--pattern-short-window 20
--pattern-long-window 50
--sequence-model adaptive
--adaptive-sequence-min-wins 2
--adaptive-sequence-min-share 0.50
--runtime-budget-minutes 240
--min-signal-return-pct 2
--max-signal-rows 0
--force-retrain
--model-cache-max-age-days 7
--max-data-lag-sessions 1
--include-rl-policy
--no-rl-policy
--portfolio-current-weights-json '{"SPY": 0.04, "MU": 0.03}'
--earnings-payload-dir /path/to/verified/earnings_payloads
--request-text "Run a full market optimization without RL"
--show-timing
--json-only
```

By default, the primary text sections include every non-RL, non-low-reliability
model buy/sell call with an absolute forecast return of at least 2%. Smart-policy
watchlists remain separate. Research forecast visibility is also separate from
execution authorization: missing broker state keeps executable allocation at
zero without erasing a qualified research forecast. Published reliability
requires at least 8 raw out-of-sample observations and 8 horizon-strided
non-overlapping windows, positive MAE skill versus a zero-return forecast,
positive Brier skill versus the training-period direction base rate, positive
direction skill above that base rate, at least a 50% realized direction hit
rate, calibration error no greater than 20%, and a Brier score no greater than
0.30. Missing or malformed validation evidence fails closed. Use
`--min-signal-return-pct` to adjust the threshold and `--max-signal-rows` only
when a report-length cap is needed.

Daily OHLCV inputs fail closed when they trail the latest completed market
session by more than `--max-data-lag-sessions`. An incomplete current-session
daily bar is removed before forecasting. This prevents a failed provider call
from silently publishing an old cache as a current ranking.

Provider symbol mappings live in `agent/market_data_symbols.json`. The display
symbol `PEPE-USD` uses Yahoo's `PEPE24478-USD` feed and a separate cache. The old
`PEPE-USD` cache is retained but never merged into or used as a fallback for the
corrected feed. History metadata records the requested symbol, provider symbol,
and whether a refresh used cached prices. Source mapping evidence is recorded
in the configuration. SPCX keeps its existing ticker; its short history can
produce a research forecast without enough observations for validation. Missing
validation scores remain unavailable and prevent signal qualification instead
of crashing report generation.

Both the local report and `--json-only` output include `prediction_ledger`
evidence. Each non-RL matured cohort includes `performance_diagnostics` with
fixed baseline comparisons, date coverage, duplicate counts, and a separate
subset of non-overlapping windows per asset. See `POLICY_EVALUATION.md` for
interpretation and a read-only audit command. These diagnostics do not change
the signal thresholds or authorize allocations.

`--history-days` is an actual calendar lookback: the overnight value `1825`
means approximately five years, not a doubled provider request. If a shared
on-disk cache begins after the requested start, the loader requests the missing
history. A shorter on-demand request returns only its deterministic window but
does not truncate the longer cache needed by the next overnight run. Each
symbol snapshot and the market-context metadata record requested start,
available start, row count, and whether provider history was limited.

Adaptive LSTM/Transformer compute also fails closed. Evidence is read only from
complete reports in payload `generated_at` order and must be out-of-sample,
horizon-spaced, unique by symbol/as-of/horizon, non-overlapping, and positive on
MAE, Brier, and direction skill. Equity spacing uses the US trading calendar;
crypto spacing uses UTC calendar days. The overnight profile also rotates at
most two deterministic exploration symbols so evidence can accumulate. All
sequence outputs, including exploration, remain research-only and cannot enter
the live ensemble or published signal until an independent promotion gate is
implemented and passed. An explicit `--adaptive-sequence-symbols` override
runs both sequence families for those named symbols, still research-only.

Do not rank RL against price forecasters by forecast MAE. RL is a target-weight
policy and has a different objective. The normal overnight profile retains
XGBoost as a live direct-model component/fallback and adaptive sequence models
as research-only comparisons. The fixed champion order above remains the live
forecasting baseline.

Positive allocation targets fail closed unless the workflow supplies verified
current executed weights through `--portfolio-current-weights-json` and enough
price history exists to build the full covariance matrix. A previous
recommendation file is not broker state and cannot authorize a new allocation.
Fetch current weights from the broker immediately before this command; never
hard-code them in the workflow.

Earnings results are interpreted on every run and appear in the Telegram text.
For near-immediate alerts during an earnings window, trigger a lightweight or
quick-profile run every five minutes and retain n8n deduplication by the
reported event timestamp. A scheduled/imprecise provider timestamp is
display-only and cannot affect allocation; policy use requires a verified
publication time, comparable actual/estimate data, and the event's effective
trading session.

For richer results, have the earnings workflow write one canonical
`SYMBOL.json` file per company into `--earnings-payload-dir`. The payload may
contain EPS, revenue, and guidance:

```json
{
  "symbol": "MU",
  "reported_at": "2026-07-29T16:05:00-04:00",
  "timestamp_quality": "provider_reported",
  "eps": {"actual": 1.10, "estimate": 1.00},
  "revenue": {"actual": 9000000000, "estimate": 8700000000},
  "guidance": {"direction": "raised"},
  "source": "verified-provider"
}
```

The interpreter rejects a mismatched symbol, future publication, stale event,
missing comparable values, or a release that is not yet effective for the
decision session.

Recommended nightly profile:

```bash
--run-profile overnight
```

Fast fixed-settings fallback profile:

```bash
--run-profile scheduled
```

Manual optimized adaptive profile:

```bash
--run-profile quality
```

Manual full-universe deep research profile:

```bash
--run-profile research
```

Quick answer profile:

```bash
--run-profile quick
```

## On-demand command safety

For Telegram on-demand runs, pass the original user text into the runner:

```bash
cd /Users/amirexir/Documents/GitHub/portfolio && .venv/bin/python market_agent/daily_ml_forecast_report.py --run-profile quick --request-text "{{$json.message.text}}" --json-only
```

The Python runner now treats phrases like `without RL`, `no RL`, `skip RL`, and `exclude reinforcement` as a hard override. That override forces:

```text
primary_model = Best Validation
include_rl_policy = false
```

even though RL is otherwise enabled by default, and even if an upstream n8n model emits `primary_model = RL Policy` or `--include-rl-policy`.

Use `--run-profile overnight` for the normal nightly run,
`--run-profile scheduled` for a fast fixed-settings fallback, and
`--run-profile quick` for on-demand answers. Use `--run-profile quality` only
for an explicit optimized adaptive comparison that also requests the
one-session horizon. Reserve `--run-profile research` for explicit manual deep
research: it trains both LSTM and Transformer for every symbol and for each
requested horizon, so a full 80-symbol 1-day plus 30-day run can take several
hours. If you want the report text and Telegram message to stay clean, omit
`--show-timing`; timing details are still saved in the JSON file.

General market news remains a separately published point-in-time digest. It is
not injected into price-model training or signal scoring because the repository
does not yet contain a timestamped historical news panel suitable for leakage-
safe walk-forward validation. Earnings context remains a point-in-time policy
overlay. This distinction is stated in every generated report.

The report uses the same Yahoo Finance data path and the same Ridge, XGBoost,
Neural Net, optional LSTM/Transformer, and Ensemble forecast comparison used in
the Streamlit app. Live direct-model fits are deliberately cold: existing
Ridge/XGBoost/sequence artifact helpers are not reused for live predictions
until equivalent warm-start outer-holdout evidence exists. Sequence outputs
are research-only. RL is optional shadow policy diagnostics and is off in the
overnight profile unless explicitly requested. The per-symbol result cache
avoids repeating an unchanged fit for up to `--model-cache-max-age-days`; use
`--force-retrain` to bypass that result cache and recompute the comparison.
If you omit `--symbols`, the script uses the full default stock, ETF, commodity, crypto, and meme-crypto universe from the app.
The text report and JSON rows include the recognized primary pattern, validation MAE, direction hit rate, and per-model returns for each ranked ticker, so the n8n summary and website table can describe the same pick.
The JSON payload includes all model snapshots per symbol, which makes it usable by the app and by an LLM-driven n8n branch without rerunning forecasts.
