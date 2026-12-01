# ERCOT Grid Intelligence Dashboard

A comprehensive Streamlit dashboard for monitoring ERCOT grid operations, featuring:
- Real-time load analysis
- ML-powered load forecasting (XGBoost or Random Forest)
- Renewable generation tracking (Wind & Solar)
- Real-time LMP pricing
- Resource outage monitoring
- An interactive Grid Atlas for generation, substations, transmission corridors, data-center clusters, and price hubs

This is the single dashboard linked from the portfolio. Load forecasting is one
feature within it; "ERCOT Load Forecast Dashboard" was an older portfolio label
for this same application. The browser title, application header, and portfolio
now use **ERCOT Grid Intelligence Dashboard**.

The Grid Atlas ships with a clearly labeled prototype dataset. Price values are illustrative and approximate locations are not intended for operational use. Its data model is ready for later replacement with scheduled EIA-860, FERC/HIFLD, ERCOT GIS, and settlement-point feeds.

## 🔐 Setup Credentials (Choose One Method)

### Method 1: Streamlit Cloud Secrets (RECOMMENDED for Production)

**Perfect for deployed apps - credentials are encrypted and never in your code!**

1. Deploy to Streamlit Cloud: https://share.streamlit.io/
2. Go to App Settings → **Secrets**
3. Paste your credentials:
   ```toml
   ERCOT_USERNAME = "your_email@example.com"
   ERCOT_PASSWORD = "your_password"
   ERCOT_CLIENT_ID = "fec253ea-0d06-4272-a5e6-b478baeecd70"
   ERCOT_SUBSCRIPTION_KEY = "your_subscription_key"
   ```
4. Click "Save" - Done! 🎉

**See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for detailed instructions.**

### Method 2: Local Secrets File (For Local Development)

1. Create the secrets file:
   ```bash
   mkdir -p .streamlit
   nano .streamlit/secrets.toml
   ```

2. Add your credentials (same format as above)

3. Save and restart Streamlit

### Method 2: Environment Variables

**macOS/Linux:**
```bash
export ERCOT_USERNAME="your_email@example.com"
export ERCOT_PASSWORD="your_password"
export ERCOT_CLIENT_ID="fec253ea-0d06-4272-a5e6-b478baeecd70"
export ERCOT_SUBSCRIPTION_KEY="your_subscription_key"
```

**Windows (PowerShell):**
```powershell
$env:ERCOT_USERNAME="your_email@example.com"
$env:ERCOT_PASSWORD="your_password"
$env:ERCOT_CLIENT_ID="fec253ea-0d06-4272-a5e6-b478baeecd70"
$env:ERCOT_SUBSCRIPTION_KEY="your_subscription_key"
```

**Permanent (add to ~/.zshrc or ~/.bashrc):**
```bash
echo 'export ERCOT_USERNAME="your_email@example.com"' >> ~/.zshrc
echo 'export ERCOT_PASSWORD="your_password"' >> ~/.zshrc
echo 'export ERCOT_CLIENT_ID="fec253ea-0d06-4272-a5e6-b478baeecd70"' >> ~/.zshrc
echo 'export ERCOT_SUBSCRIPTION_KEY="your_subscription_key"' >> ~/.zshrc
source ~/.zshrc
```

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Set the following environment variables:

```bash
export ERCOT_USERNAME="your_username"
export ERCOT_PASSWORD="your_password"
export ERCOT_CLIENT_ID="your_client_id"
export ERCOT_PUBLIC_KEY="your_api_key"  # Optional
```

## Usage

```bash
streamlit run ercotapi.py
```

Then open your browser to `http://localhost:8501`

### Stock Market Calendar

Open **Stock Market Calendar** or visit `/?view=market-events` for Federal
Reserve decisions and earnings dates from the stock agent's watchlist. This
public view works before ERCOT sign-in. Event dates use U.S. Eastern time.
Each entry shows its source, available expectations, and the agent's
interpretation for equities. Reported results appear when a source supplies
them. Cached events carry their last verification time when available.

**Refresh data** checks the calendar sources again. The dashboard can run that
check independently of the scheduled Telegram workflow.

## API Endpoints Used

- **np6-345-cd/act_sys_load_by_wzn**: Actual system load by weather zone
- **np3-565-cd/lf_by_model_weather_zone**: 7-day load forecast
- **np4-732-cd/wpp_hrly_avrg_actl_fcast**: Wind power production (actual & forecast)
- **np4-737-cd/spp_hrly_avrg_actl_fcast**: Solar power production (actual & forecast)
- **np6-788-cd/lmp_node_zone_hub**: Real-time LMPs at hubs and nodes
- **np3-233-cd/hourly_res_outage_cap**: Hourly resource outage capacity

## Machine Learning Model

The dashboard uses XGBoost when installed, otherwise Random Forest. Charts and
saved-run tables name the estimator that actually produced each forecast;
loading an older Random Forest run in an XGBoost runtime does not relabel it.
XGBoost is a boosted-tree regressor here: it learns from calendar features and
past load, then feeds each predicted hour into the next recursive step. The pure
[`load_forecast.py`](load_forecast.py) module owns feature construction,
evaluation, and recursive forecasting. The existing dashboard entry point and
six-value `train_load_forecast_model` return interface are preserved.

- Requires at least 48 consecutive hourly actual-load observations in MW.
  Source timestamps are sorted; duplicates, gaps, missing/nonfinite values,
  negative system load, and interval mismatches produce actionable errors.
  No timestamps or missing loads are invented. Offset-aware timestamps retain
  elapsed-hour semantics through daylight-saving transitions; ambiguous naive
  repeated hours must be resolved upstream.
- Calendar features, 1-hour/24-hour lags, and 3-hour/24-hour rolling statistics
  use only observations before the target hour. Automatic model selection uses
  expanding-window cross-validation within the first 80% of eligible rows;
  scaling is fitted separately inside each fold.
- The final 20% is a chronological **one-hour-ahead holdout**, evaluated with
  observed lag updates. MAE/RMSE are in MW; 1-hour and 24-hour lag MAE
  provide same-row baselines. The latter uses 24 elapsed hours, which may differ
  from the same local clock hour on the previous day at DST transitions.
  These scores do **not** establish recursive
  24-hour forecast performance. Repeated manual tuning against this holdout
  also makes it unsuitable as a final independent test.
- After evaluation, a fresh model is fitted to all eligible observations for
  the next 24 hours. Every recursive step advances the previous-day lag and
  recomputes all rolling statistics using available history and predictions.
- Unchanged data/settings reuse cached fits for up to one hour. Downloadable
  evaluation JSON records source-data hash, time ranges, row counts, features,
  seed, model settings, library versions, baseline scores, and forecast origin.

The comparison offers 7, 14, or 30 days of public actual-load history. This is
still a small exploratory sample. Optional forecast-weather inputs are described
below; model weather inputs are disabled by default. No calibrated uncertainty intervals or
seasonal/operational validation are provided.

### Weather forecasts and learning from actual load

Each new run refits on updated actual load. Saved prospective runs are scored
against later actuals, but those errors **do not automatically correct, tune, or
promote a model**. Telegram reactions and regulatory/news documents are not
training data. The private report includes the latest fully observed 24-hour run
among the five most recent saved runs, when available. It reports model and ERCOT
MAE on identical hours, with the original issue time and weather mode; overlapping
runs are not pooled.

[`weather_forecast.py`](weather_forecast.py) captures hourly temperature forecasts
from the [NWS API](https://www.weather.gov/documentation/services-web-api).
[`weather_locations.json`](weather_locations.json) configures separate Houston,
Dallas, Austin, San Antonio, Corpus Christi, and Midland point predictors. These
are experimental geographic proxies, **not ERCOT weather-zone centroids or
load-weighted temperatures**. No regional weights are invented. The adapter
converts Fahrenheit to Celsius and preserves UTC instants through DST.

The scheduled shell launcher defaults to `collect`, using the identifying
User-Agent `ercot-load-forecast/1.0`, so subsequent scheduled runs build weather
history while retaining the load/calendar model. Direct Python and dashboard
calls default to `off`. Override these in the **forecast runner's environment**
(and in the dashboard environment if it should use the same mode):

```sh
export ERCOT_WEATHER_MODE=collect
export ERCOT_WEATHER_USER_AGENT='ercot-load-research/1.0 (your contact website or email)'
# Optional persistent paths, outside the repository:
export ERCOT_WEATHER_STORE=/path/to/persistent/weather-forecasts.sqlite
# Optional location override; same schema as the versioned JSON:
export ERCOT_WEATHER_LOCATIONS_FILE=/path/to/weather_locations.json
```

- `off` (Python/dashboard default): existing load/calendar model; no weather requests.
- `collect` (shell launcher default): archive real forecast vintages while the load/calendar model runs.
  Collection failures are visible in saved metadata and report text. Partial
  successful captures remain archived; missing sites are never filled.
- `model`: require forecast-weather inputs during training and every recursive
  prediction step. Missing/stale weather or insufficient history fails the model
  comparison explicitly; the report retains valid official ERCOT text. It does
  not silently switch back to a different model.

Run `scripts/run_ercot_load_forecast.sh --compare` to collect and inspect JSON
without sending Telegram messages. The default weather store is
`~/.cache/ercot-grid-dashboard/weather-forecasts.sqlite` (or `XDG_CACHE_HOME`).
`ERCOT_WEATHER_MAX_AGE_HOURS` defaults to 18 and must be positive and at most 48.
The NWS API requires an identifying User-Agent; no API key is used. Its linked
`forecastHourly` endpoints, source bytes, SHA-256 hashes, provider update and
generation times, and actual first retrieval times are preserved in an append-only
SQLite archive. Requests have timeouts, size limits, and an official-host allowlist.

The archive starts empty. It never backdates availability, downloads observations
as a substitute for forecast vintages, or claims historical forecasts were known
before this collector retrieved them. Training selects the latest available
forecast at one hour before each load target. Recursive predictions freeze one
weather information cutoff for the entire horizon. Already-started bridge hours
require weather captured before those hours began. Missing weather excludes
training rows without moving the original load-history 80/20 time boundary.
Weather mode requires at least 48 eligible hours, including 24 before that
boundary and two within the holdout. With the default 30-day history, initial
collection normally takes more than a week to reach that training partition;
outages or missing coverage can extend this. Meeting these minimums does not
establish model quality.

Enable `model` only for an experiment after adequate archive coverage. Evaluate
saved forecasts prospectively against actual MW, ERCOT, and load/calendar and
seasonal baselines on comparable windows before changing audience-facing claims.
Weather integration has **not** demonstrated better accuracy. One-hour holdout
scores do not establish 24-hour skill, and geographic coverage, humidity, extreme
weather, holidays, and longer seasonal training remain limitations.

Offline validation, including captured-vintage availability, source integrity,
missing bridge hours, and the real archive-to-model-to-ledger path:

```sh
python -m unittest ERCOTAPI.tests.test_weather_forecast \
  ERCOTAPI.tests.test_load_forecast_weather \
  ERCOTAPI.tests.test_load_forecast_launcher \
  ERCOTAPI.tests.test_weather_comparison_service \
  ERCOTAPI.tests.test_comparison_report -v
```

### Official ERCOT versus the experimental model

Open **Load Forecast Comparison**, or append `?view=forecasts` to the dashboard
URL. This view uses public ERCOT sources and does not require API credentials.
The operations **Load & Forecast** tab uses the same component.

- **Official 7-day outlook** plots every hourly `SystemTotal` value from one
  identified NP3-561-CD archive, with publication/retrieval time and source link.
- **Run model comparison** trains the existing model on continuous NP6-345-CD
  actual-load archives, augmented with completed current-day hours from ERCOT's
  GEN-527-UI display. It predicts any short unobserved bridge recursively and
  compares the next 24 complete future intervals. Actuals more than four hours
  old and official forecasts more than three hours old block the comparison.
- Each run freezes both forecasts before the target hours start. The comparison
  chart always uses that run's saved official vintage; refreshing the current
  official outlook cannot silently replace it. Mean/maximum forecast differences
  measure disagreement, **not accuracy**.
- **Update accuracy scores** retrieves available actuals and scores both saved
  forecasts on identical observed hours. MAE, RMSE and signed bias are MW.
  Future and missing actual hours are reported separately. Actual revisions
  are appended, while scoring keeps the first recorded actual observation.
  Scores are per run; overlapping runs are not pooled, and different forecast
  issue times/lead times remain visible in the JSON export.

Domain logic is isolated in `forecast_comparison.py`; source loading in
`actual_load_report.py`; orchestration in `forecast_comparison_service.py`;
and Streamlit presentation in `forecast_comparison_panel.py`. The actual-data
loader preserves Central-time DST intervals and never interpolates missing
observations. Transient actual-source failures receive at most three download
attempts; persistent errors identify the failed source and safe HTTP status.
Source hashes, model parameters, library versions, training/test
ranges and timestamps are saved with each comparison.

The append-only SQLite ledger defaults to
`~/.cache/ercot-grid-dashboard/forecast-comparisons.sqlite` (or `XDG_CACHE_HOME`).
Set **`ERCOT_COMPARISON_STORE`** to a persistent writable path for retained
history. `ERCOT_ACTUAL_LOAD_CACHE_DIR` configures the bounded daily-archive
cache. Streamlit hosting may reset local storage on redeployment; download
comparison JSON to retain evidence. The dashboard creates runs on request;
Telegram creates a current comparison when its load command or schedule runs.
A separately hosted dashboard and Telegram runner keep separate server-local
histories unless configured to share storage. No winner is claimed before
actuals are available.

```sh
python -m unittest ERCOTAPI.tests.test_actual_load_report \
  ERCOTAPI.tests.test_forecast_comparison \
  ERCOTAPI.tests.test_forecast_comparison_service \
  ERCOTAPI.tests.test_forecast_comparison_panel -v
```

Offline regression checks (no credentials or API requests):

```sh
# From the repository root, with this project's requirements installed:
python -m unittest ERCOTAPI.tests.test_load_forecast -v
```

## Dashboard Controls

- **Historical Days Slider**: Select 1–90 days for API operations; the load
  comparison has its own 7/14/30-day model-history selector
- **Tabs**: Navigate between Load Analysis, Renewables, Pricing, and Outages
- **Interactive Charts**: Hover for details, zoom, pan, and download plots

## Data Refresh

- Real-time data updates based on ERCOT's publication schedule
- Load data: hourly
- Wind/Solar: hourly averages
- LMPs: every 5 minutes (SCED interval)
- Outages: hourly

## Performance Tips

- The first 30-day actual-load download can take about a minute; immutable
  daily archives are reused on later requests
- Run the load comparison with its explicit button; unchanged model fits are cached
- Large date ranges may take longer to fetch and process

## Future Enhancements

- [ ] Add DAM (Day-Ahead Market) price forecasting
- [ ] Implement anomaly detection for outages
- [ ] Add ancillary services analysis
- [ ] Include weather correlation analysis
- [ ] Deploy alerts for high price events

## ERCOT News Workflow

### Telegram commands and scheduled load forecasts

The combined agent's private-chat keyboard includes **ERCOT news**
(`/ercot_news`) and **ERCOT load forecast** (`/ercot_load`). Type `/help` to
reopen the keyboard. News requests return the existing digest directly;
scheduled news publication retains its new-item filtering.

The **@ERCOTNEWS** channel is for news and revision-request updates. Forecast
comparisons are excluded from channel delivery. To apply this delivery setting
to an older installed workflow without changing its news or revision processing,
stop n8n while no executions are running or waiting, then run:

```bash
python scripts/repair_n8n_ercot_publication.py \
  --database /path/to/n8n/database.sqlite \
  --backup /private/backup-directory/n8n-before-private-forecasts.sqlite \
  --forecast-delivery-only
```

Restart n8n afterward. This updates each current/active/published version
independently and retains a private database backup. It installs the forecast
delivery defaults: scheduled runs archive without sending, and `/ercot_load`
replies only to its requester. The repair itself sends no Telegram messages.

The repaired load workflow compares a current **official ERCOT** system-wide load
forecast with the experimental model. `/ercot_load` replies only to its requester;
it never broadcasts to the public channel. Scheduled forecasts continue computing
and saving comparisons, with public delivery disabled by default. Set an explicit
private owner chat ID when installing the repair to receive the scheduled reports.
Without an owner destination, scheduled runs archive without sending. Delivered
reports contain **one PNG graph with both forecast curves on the same axes**,
covering the same 24 complete future hourly intervals.
The legend names the recorded method, such as **XGBoost · experimental** or
**Random Forest · experimental**; it does not say “my model.” The chart uses
hourly MW values without smoothing, with Central-time interval labels and
separate official-publication and model-issuance times. It does not add a second
seven-day graph. The accompanying text covers the paired 24-hour window,
source links, peak intervals, and the model-versus-ERCOT differences. Those
differences measure disagreement, not accuracy. The official seven-day outlook
remains available in the dashboard. The CLI's default mode without `--compare`
retains the official seven-day and daily-peak summary. Source hour-ending labels remain in the JSON; displayed
intervals use readable bounds such as **6–7 PM CT** for HE 19.

The forecast source is ERCOT's public **NP3-561-CD, Seven-Day Load Forecast by
Weather Zone**, including its `SystemTotal` field. The report links the exact
downloaded archive and records its hash. The experimental forecast uses the
same existing load-model service as the dashboard, with 30 days of actual-load
history by default, with optional weather modes described above. Its separately generated predictions
are saved before the target hours begin.

The load workflow has its own schedule trigger, copied from the existing ERCOT
news schedule. It runs independently so a news or document-monitor error cannot
prevent a forecast run. On the current installation, the shared schedule is
**6:00 AM and 3:00 PM America/Chicago** (7:00 AM and 4:00 PM in n8n's existing
America/New_York timezone). No market/news times or workflow timezone are
changed. If moving the workflow, verify the instance timezone and update the
chat help times to match. Runs require the host and n8n to be running.

Publication policy and computation cadence are separate. This avoids notifying
channel subscribers for every diagnostic run while retaining evidence for model
evaluation. To configure the stopped-service repair, pass
`--ercot-forecast-owner-chat-id YOUR_PRIVATE_NUMERIC_CHAT_ID` to
`scripts/repair_n8n_market_optimization.py`, or set `ERCOT_FORECAST_OWNER_CHAT_ID`
in the **repair command's** environment. The ID must identify a private user chat.
Keep this setting when rerunning the repair; omitting it restores archive-only
scheduled runs. `--publish-scheduled-ercot-forecasts` explicitly opts back into
the existing twice-daily public schedule; it never makes private requests public.
Repository changes do not update an already installed n8n workflow automatically.

The report rejects stale vintages (over three hours by default), missing hourly
coverage, duplicate intervals, invalid MW values and unsupported DST labels.
An unavailable notice is delivered instead of substituting old or invented
values. If the model comparison fails, the valid official text remains available
with an explicit notice and **no substitute image**; the older two-panel chart
is not sent as though it were a comparison. Chart generation/upload failures
also retain the valid text and show a visible notice. The current daylight-saving convention is checked with 23/25-hour
calendar fixtures; unsupported source conventions fail visibly. Telegram output
is split without discarding the final days.

```sh
# Fetch and inspect JSON locally; this command sends no messages:
scripts/run_ercot_load_forecast.sh

# Generate the saved comparison and one combined PNG, as the workflow does:
scripts/run_ercot_load_forecast.sh --chart --compare

# Offline regression checks:
python -m unittest ERCOTAPI.tests.test_load_forecast_report \
  ERCOTAPI.tests.test_forecast_comparison_chart \
  ERCOTAPI.tests.test_load_forecast_chart \
  ERCOTAPI.tests.test_load_forecast_workflow market_agent.tests.test_chat_commands
```

The launcher uses the repository's `.venv/bin/python`; override it with
`ERCOT_FORECAST_PYTHON`, and set `ERCOT_REPO_ROOT` for a relocated checkout.
`ERCOT_LOAD_FORECAST_MAX_AGE_HOURS` controls the freshness limit.
`ERCOT_LOAD_FORECAST_INDEX_URL` may override the index URL but must remain on
the official HTTPS ERCOT host. No ERCOT API credentials are needed for this
public report. The versioned n8n repair incorporates
`load_forecast_workflow.py`; use the existing stopped-service/backup procedure
in `scripts/repair_n8n_market_optimization.py`, then register the updated
Telegram menu with `scripts/configure_market_telegram_commands.py`.

This repo also supports a news pipeline for:

- ERCOT announcements
- Data center news
- NOGRR updates
- PGRR updates

### Workflow Pattern

1. Have your n8n workflow write a news summary file into `ERCOTAPI/news_summaries/`.
2. Use a filename prefix that matches the category:
   - `ercot_news_`
   - `datacenter_news_` or `data_center_news_`
   - `nogrr_`
   - `pgrr_`
3. The dashboard will automatically show the latest file for each category.
4. The Telegram workflow script can send a digest when a new file appears.

These generated news summaries and `ERCOTAPI/market_agent/` outputs are
intentionally excluded from the shared RAG store, so they do not change chatbot
retrieval. Do not point official ingestion at the whole `ERCOTAPI/` directory.

### Telegram Secrets

Set these environment variables or Streamlit secrets for the ERCOT news bot:

```toml
ERCOT_NEWS_TELEGRAM_BOT_TOKEN = "your_bot_token"
ERCOT_NEWS_TELEGRAM_CHAT_ID = "@ERCOTNEWS"
```

Optional:

```toml
ERCOT_NEWS_STATE_FILE = "/path/to/.ercot_news_state.json"
ERCOT_NEWS_DRY_RUN = "false"
ERCOT_NEWS_FORCE_SEND = "false"
ERCOT_NEWS_SEND_NO_UPDATES = "false"
```

### Run the News Workflow

```bash
python ercot_news_workflow.py
```

If you prefer n8n, call the script from a command node or reuse the same file
naming convention. Writing a summary to GitHub's remote `generated-output`
branch does not update the official RAG corpus.

The active combined n8n workflow uses `news_digest.js` for scheduled articles.
It keeps canonical article URLs and normalized titles in n8n's persistent node
static data, accepts only ERCOT/Texas grid articles with source timestamps from
the last 36 hours, and publishes up to eight previously unseen articles. Its
first successful scheduled run records a baseline without reposting the existing
feed. All eligible feed items, including items beyond the eight-item limit, are
recorded to avoid replaying a backlog on the next run. Identities are retained
for 45 days; changing tracking parameters or headline punctuation does not make
an article new. API errors fail the execution instead of producing news text.
Article previews use complete sentences from the feed description, up to 260
characters. If only a fragment is available, the digest checks the feed's
article text for a complete sentence. When neither has one, the entry contains
just the headline, source (if supplied), publication date, and link.
Explicit Telegram requests may repeat the current digest only in the direct reply.
Scheduled runs with no new items produce no channel post or GitHub summary.

The file monitor retains exact source bytes and SHA-256 provenance, but compares
HTML main content and attachment links before reporting an update. Changes only
to scripts, tracking values, or shared navigation do not create news events.
It compares previous archived bytes during migration, preserving real status,
text, and attachment changes. Summaries retain the available proposal status;
a changed page alone does not establish filing, approval, or effectiveness.
The dashboard reports the age of the latest brief; this is not a service health
check, because healthy scheduled runs can intentionally publish nothing.

The repaired scheduled filing parser withholds metadata-only extraction notices
(including unsupported `.xls` ballots) and newly discovered attachments whose
source date is more than seven days old. A discovery date is not a publication
date. Substantive changes to a known document remain eligible even if its
original date is old. Unknown source dates remain eligible when content exists;
this is a noise filter, not a verified regulatory-materiality classifier. Private
news requests retain the full notices, and all documents continue through the
existing archive/ingestion path. Suppressed counts/reasons remain in execution
data. Install `repair_n8n_ercot_publication.py` for these filing filters and
`repair_n8n_market_optimization.py` for forecast delivery routing; both use the
existing stopped-service/backup procedure. Neither repair sends a message.

To install these workflow changes, stop n8n while no executions are running or
waiting, then run from the repository root:

```bash
python scripts/repair_n8n_ercot_publication.py \
  --database /path/to/n8n/database.sqlite \
  --backup /private/backup-directory/n8n-before-ercot-repair.sqlite
```

Restart n8n afterward. The repair validates and updates the draft and each
current/active/published version independently, keeps unrelated nodes and static
data, and backs up the database before writing. Store the backup privately because
it contains n8n account data. n8n commits article history after successful production
executions; manual editor tests do not establish persistent publication history.
This suppresses repeated feed items, but does not guarantee exactly-once delivery
across overlapping executions or partial downstream publication failures.
Existing summary archives are retained as originally published.

Offline regression checks (Node.js is needed for n8n Code-node tests):

```bash
python -m unittest ERCOTAPI.tests.test_news_pipeline \
  ERCOTAPI.tests.test_news_digest ERCOTAPI.tests.test_news_workflow_database \
  ERCOTAPI.tests.test_link_monitor
```

For Telegram QA calls into the retriever API, set `ERCOT_RETRIEVER_API_URL` in
your n8n environment. The local launcher now also accepts `ERCOT_RAG_API_HOST`
and `ERCOT_RAG_API_PORT` so the API can bind to `0.0.0.0` when n8n runs in a
container or on a different host.

## ERCOT Document Monitor

You can also monitor ERCOT committee and market-rule pages directly for newly posted files or meeting-detail links.

### Links File

The watcher reads `ERCOTAPI/ercot_links` with one entry per line:

```txt
NPRR = https://www.ercot.com/mktrules/issues/reports/nprr
NOGRR = https://www.ercot.com/mktrules/issues/reports/nogrr
PGRR = https://www.ercot.com/mktrules/issues/reports/pgrr
OBDRR = https://www.ercot.com/mktrules/issues/reports/obdrr
SCR = https://www.ercot.com/mktrules/issues/reports/scr
PROTOCOLS = https://www.ercot.com/mktrules/nprotocols/current
PLANNING GUIDE = https://www.ercot.com/mktrules/guides/planning/current
OPERATING GUIDE = https://www.ercot.com/mktrules/guides/noperating/current
MARKET NOTICES = https://www.ercot.com/services/comm/mkt_notices/archives
PUBLIC NOTICES = https://www.ercot.com/services/comm/mkt_notices/notices
SSWG = https://www.ercot.com/committees/ros/sswg
DWG = https://www.ercot.com/committees/ros/dwg
RPG = https://www.ercot.com/committees/other/rpg
RTP = https://www.ercot.com/mp/data-products/data-product-details?id=pg7-048-m
LLWG = https://www.ercot.com/committees/tac/llwg
RIWG = https://www.ercot.com/committees/other/riwg
TAC = https://www.ercot.com/committees/tac
BOARD OF DIRECTORS = https://www.ercot.com/committees/board
```

### Run the Monitor

```bash
scripts/run_ercot_link_monitor.sh
```

It prints a JSON payload with:

- `has_updates`: whether new items were found
- `changes`: each new file/page with source, URL, type, and summary
- `telegram_text`: a ready-to-send HTML message

### Telegram / n8n Integration

Optional environment variables:

```bash
export ERCOT_LINK_TELEGRAM_BOT_TOKEN="your_bot_token"
export ERCOT_LINK_TELEGRAM_CHAT_ID="@ERCOTNEWS"
export ERCOT_LINK_SEND_TELEGRAM="true"
```

If `ERCOT_LINK_SEND_TELEGRAM=true`, the script sends the Telegram message itself when new items are found. `ERCOT_LINK_TELEGRAM_CHAT_ID` defaults to `@ERCOTNEWS`, so the bot token only needs to belong to a bot that is allowed to post in that channel.

For n8n, the simplest pattern is:

1. `Schedule Trigger`
2. `Execute Command` running `/path/to/repo/scripts/run_ercot_link_monitor.sh`
3. `Code` node: parse the JSON output and check `has_updates`
4. `IF` node: only continue when `has_updates === true`
5. `Telegram` node: send `telegram_text`

For a relocated checkout, set `ERCOT_REPO_ROOT`; the launcher also accepts
`ERCOT_MONITOR_PYTHON` and can read the OpenAI key from the macOS Keychain
without placing it in the workflow JSON.

The monitor keeps local URL state in `ERCOTAPI/.ercot_link_state.json`. It also
archives official documents under `ERCOTAPI/NEWS/official/` using their SHA-256,
writes provenance sidecars, follows issue-detail attachments, and invokes the
central incremental RAG pipeline for newly downloaded eligible 2026+ technical
files after each scan. Unchanged hashes reuse vectors. Known URLs are rechecked
so content replaced at the same URL is detected without duplicate chunks.

### Saved dashboard document feed

The Documents & Changes tab reads `latest_ercot_updates.json`. Successful
ingestion batches merge into this cumulative feed; a small batch must not
replace earlier revision requests. The feed keeps the latest observed copy of
each URL, deduplicates identical content, and retains official issue descriptions
for unaffected revisions. First-download timestamps remain available separately
from the latest observation, including when ERCOT restores older content at a URL.
Attachment filenames take precedence over incidental references to other xRRs
in their titles. Raw archive bytes and sidecars remain unchanged by feed recovery.

The dashboard shows the feed generation time. This is a publication timestamp,
not a monitor health check or a claim that every source was checked at that time.
**Refresh data** reloads the deployed feed; it does not run document ingestion or
transfer a local feed to Streamlit Cloud. Publish the repaired JSON together with
the application changes through the existing deployment process.

To recover a truncated feed from the durable local archive, run from the repository
root with the project environment:

```bash
python -m ERCOTAPI.latest_updates --rebuild-archive \
  --archive-root ERCOTAPI/NEWS/official \
  --output ERCOTAPI/latest_ercot_updates.json
```

Recovery reads official archived metadata and issue pages without downloading,
sending notifications, or requesting embeddings. It selects the latest observation
per source URL, excludes notices and discovery/library navigation, and applies
the existing 2026+ metadata/year scope. An older issue can appear through its
2026 materials; its issue-page posting date remains the original date. A missing
or invalid archive aborts recovery. Archive records predating observation-time
tracking fall back to their original download timestamps.

The feed and chatbot index have separate coverage: recovering a material in the
feed does not add it to the hosted assistant's index or establish that a proposal
is effective. Source descriptions and recorded actions remain evidence from the
saved pages. Publication errors retain the previous feed and appear in the
monitor JSON; use archive recovery if a failed batch is no longer queued.

Offline regression checks:

```bash
python -m unittest ERCOTAPI.tests.test_latest_updates \
  ERCOTAPI.tests.test_revision_identity ERCOTAPI.tests.test_link_monitor \
  ERCOTAPI.tests.test_document_feed_app ERCOTAPI.tests.test_dashboard_styles
```

To bound work on large report pages, the monitor considers the newest 100
numeric revision candidates and rechecks at most 10 already-known candidates
per source on each run. Override those defaults with
`ERCOT_LINK_REPORT_WINDOW` and `ERCOT_LINK_MAX_KNOWN_RECHECKS_PER_SOURCE`;
`ERCOT_LINK_MAX_ITEMS_PER_SOURCE` controls the unseen backlog processed per run.
`ERCOT_LINK_MAX_UNSEEN_ATTEMPTS_PER_SOURCE` controls how far the monitor looks
past failed links, and `ERCOT_LINK_MAX_RESPONSE_BYTES` caps each streamed
archive response (50 MiB by default). Nested attachments rotate across parent
pages and are capped at 20 attempts per source per run; override that bound with
`ERCOT_LINK_MAX_NESTED_ITEMS_PER_SOURCE`.

The active source list includes revision requests (NPRR, PGRR, NOGRR, OBDRR,
and SCR), current Protocols, current Planning and Operating Guides, Market and
Public Notices, and the existing ERCOT working-group sources.

Set `ERCOT_RAG_AUTO_INGEST=false` to archive without running embeddings, or
`ERCOT_OFFICIAL_DOCUMENT_DIR=/path/to/archive` to relocate the archive. See
[RAG_INGESTION.md](RAG_INGESTION.md) for the manifest/index layout, routing,
manual update/status/rebuild commands, and recovery procedure.

## License

MIT License - See LICENSE file for details

## Author

Amir Exir, P.E., NCSO  
Power Systems Engineer | AI Researcher  
[amirexirpe.com](https://amirexirpe.com)
