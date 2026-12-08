# Power Grid GNN

Train a grid-specific screening model, predict bus voltage or branch loading, and compare its decisions with an AC power-flow solution. The project has separate workflows for historical class labels, physical distribution-feeder estimates, IEEE transmission benchmarks and a dynamic stability example. Each workflow records its case, criteria and evidence.

| Engineering question | Workflow |
| --- | --- |
| How well does it work, and where does it fail? | [Measured results, equipment coverage and qualification limits](RESULTS.md) |
| Which simulator can read my PSS®E or PSCAD case, and what does a scenario seed do? | [File support, assumptions and a tested RAW/DYR example](CASE_FORMATS.md) |
| How do I open a GE PSLF, ASPEN OneLiner or PowerWorld case? | [Case workbench, supported native formats, examples and private file imports](CASE_FORMATS.md#vendor-case-workbench) |
| Where do the buses, circuit IDs, ratings and map locations come from? | [Network one-line, source geography and equipment checks](NETWORK_GEOGRAPHY.md) |
| Can it score a new load and generation schedule in physical units? | [Feeder training, prediction and AC verification](AC_BENCHMARK.md) |
| How does the trained feeder model perform over a calendar year? | [Hourly load and solar evaluation](CHRONOLOGICAL_FEEDER.md) |
| How does a thermal GNN compare with a power-flow approximation on 2,000 buses? | [Intact thermal benchmark](ACTIVS_THERMAL.md) |
| How well does it handle unbalanced phase voltages and regulator taps? | [IEEE 13-node OpenDSS benchmark](UNBALANCED_FEEDER.md) |
| How do the IEEE cases perform under ERCOT transmission voltage bands? | [IEEE studies, rating policy and effective ERCOT criteria](ERCOT_CRITERIA.md) |
| What dynamic response was actually simulated? | [Kundur voltage recovery, damping and time-step comparison](DYNAMICS.md) |
| How do I run inference on my own compatible, labeled CSV study and future inputs? | [Classifier model packages and prediction contracts](INFERENCE.md) |

## AEGLab interactive network studies

AEGLab has a browser interface and a native Python desktop. On Windows x64, run **Set up AEGLab.cmd** in the GNN folder, choose `cuda` for a supported NVIDIA GPU or `cpu`, then open **Open AEGLab Desktop.cmd** or **Open AEGLab Browser.cmd**. On macOS, **Open AEGLab Desktop.command** starts the native editor. It opens the three-bus teaching case. Double-click a load on the one-line, change MW and power factor, apply the change and run AC power flow. The two interfaces use the same electrical engines and GNN checkpoints. [Desktop installation and study walkthroughs](AEGLAB_DESKTOP.md)

Use **Steady state → Open study files** for an AC case. Open **Help** for instructions by study and vendor, including the difference between loading equipment, verifying a saved solution and running a fresh simulation. [AEGLab study and file guide](AEGLAB_HELP.md)

Open a public network or load a supported case, search the equipment inventory, grow a one-line from any bus, edit service states and setpoints, save a derived case and run AC or N−1 studies. The one-line displays signed terminal power, bus voltage and rated loading. Companion models, portable ASPEN OLX short-circuit studies and license-free RLC circuit EMT are available from the case desk. The workspace also includes PSCAD XML project editing and device-selectable GNN inference for supported feeder models. The workspace includes a local command assistant, voltage and loading overlays, CSV and JSON exports, positive-sequence dynamic studies, and PSCAD channel review. [Open AEGLab](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab) · [Supported cases, engines and local setup](AEGLAB.md)

## Run

For the Streamlit and balanced AC workflows, use Python 3.13. From the repository root run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r GNN/requirements.txt
.venv/bin/python -m streamlit run GNN/app_streamlit_gnn_powergrid.py
```

All three existing entry points run the same **Power Grid GNN** application, including
`app_gnn_streamlit.py`, `app_streamlit_gnn_powergrid.py`, and
`app_streamlit_gnn_powergrid_GCN_N_2.py`. Source files resolve relative to the
project directory, so the working directory does not determine the data loaded.

AEGLab opens a solved Oberrhein feeder with its bus register and one-line. **Graph learning → Benchmarks** opens six recorded studies with solver versions, detection and miss counts, and an hourly feeder chart. **Graph learning → Train a model** opens the original 118-bus dataset. The [public results explorer](https://amirexirpe.com/gnn-study.html) shows the same aggregate evidence without starting Python.

### Reproduce a solver check

From **Graph learning → Transmission voltage**, choose seed `12345`, scenario index `0`, `line-open`, and **Verify against AC power flow**. Run the screen. The packaged model flags 67 of the 1,551 eligible buses. The independent pandapower AC solution finds 43 excursions. The overlap is 35, with 32 false alerts and eight misses. The GNN scores the scheduled condition before the optional AC verification. A failed solve has no reference labels.

Select **Show screened network** on the result to inspect that operating point inside AEGLab. The sampled opening in this example is MATPOWER branch row **1493**, from bus **5375** to **5346**, both at **161 kV**. Search by source bus or branch ID, set the number of branch hops, or select **Whole network** to view all 2,000 buses and 3,206 branches. Switch from **Electrical one-line** to **Geographic map** to see the case's synthetic substation locations. The map draws straight connections between terminals. Opening the explorer directly starts with the base configuration.

The [interactive portfolio one-line](https://amirexirpe.com/gnn-study.html#network) shows six buses and seven source circuits from that AC-verified opening. Choose a bus to read its voltage or expand the circuit table to distinguish parallel circuits. To reproduce its published values locally, run `.venv/bin/python -m GNN.export_public_oneline --check` from the repository root.

To inspect the 320-bus feeder visually, open **Graph learning → Feeder dispatch**, select `mv_oberrhein-voltage.gmodel`, use seed `302` and index `0`, and enable AC verification. The result shows 86 AC voltage excursions, five misses and four false alerts. Open **Feeder topology** to locate them or inspect the prediction-versus-AC scatter plot.

Run the packaged examples from the repository root. The test checks the same voltage walkthrough, a second 2,000-bus thermal case and both 320-bus models against independent AC solves. The export check verifies the published JSON against the full reports on machines that retain those reports.

```sh
.venv/bin/python -m unittest GNN.tests.test_public_demo -v
# With the full study reports available locally
.venv/bin/python -m GNN.export_public_results --check
```

Balanced steady-state reference values are produced by pandapower 3.2.1 using Newton–Raphson AC power flow. Unbalanced phase voltages and regulator behavior are solved with DSS-Python 0.15.7 and DSS C-API 0.14.5. The Kundur benchmark uses ANDES 2.0.0 for time-domain fault recovery and small-signal eigenvalue analysis. The PyTorch Geometric GNN predicts screening outcomes. The 2,000-bus thermal study also compares a physics approximation using a fixed AC base and changes in DC branch transfers. The bundled historical class labels have no verified originating solver.

Open **Graph learning → Transmission voltage** to score an intact or sampled line-opening operating point on the saved ACTIVSg2000 model. Select **Verify against AC power flow** to see accepted AC voltages, missed violations and false alerts. The page uses the checkpoint and source case in `ieee/` under `GNN/runs/reference/` or `GNN_STUDY_DIR`. [Source and checkpoint reproduction](ERCOT_CRITERIA.md)

Open **Graph learning → Transmission thermal** to compare the GNN and both DC alert rules on all 3,206 source branches under a seeded intact dispatch. Select **Verify proposed dispatch with AC power flow** for AC branch loading, false alerts and misses after a successful solve. This page uses the thermal study's zonal dispatch profile and `ieee/thermal/activsg2000-thermal.gmodel`. [Intact thermal study and reproduction](ACTIVS_THERMAL.md)

Open **Graph learning → Saved reports** to inspect transmission voltage predictions, the [2,000-bus thermal comparison](ACTIVS_THERMAL.md), hourly feeder results, unbalanced phase voltages, and Kundur voltage recovery and damping. It reads reports under `GNN/runs/reference/` or `GNN_STUDY_DIR`. A voltage waveform uses the CSV with the same filename stem as the selected dynamic JSON and a matching SHA-256.

The published [demo packages](demo/README.md) include the 320-bus voltage and thermal models, the source-identified synthetic transmission case and its two checkpoints. An unconfigured fresh checkout reads these files from `GNN/demo`. A machine with local reference studies can use the six feeder checkpoints in `GNN/runs/reference/feeder/`. `GNN_SCREEN_DIR` and `GNN_STUDY_DIR` still select an explicit study location.

Use **Train & compare** for model training and validation history, **Explore
topology** for source graph inspection, and **Evaluation** for held-out metrics.
The research/provenance note stays visible; detailed limitations and class counts
are in **Data and research assumptions**.

For a short execution check (one epoch does not establish model quality):

```sh
.venv/bin/python GNN/gnn_clean.py --mode voltage --epochs 1 --use_relu
.venv/bin/python GNN/gnn_clean.py --mode thermal --epochs 1 --use_relu
```

A longer experiment can save a report at a **new** path:

```sh
.venv/bin/python GNN/gnn_clean.py --mode voltage --model gcn \
  --epochs 100 --use_relu --seed 42 --report /tmp/gnn_voltage_evaluation.json
```

The report includes source CSV SHA-256 hashes, feature names, source limitations,
random seed, hyperparameters, package versions, execution time, scenario IDs in
each split, normalization parameters, selected epoch, held-out metrics, per-class
support/precision/recall/F1, confusion matrix, and global and per-entity training-history baselines. The UI exports the selected model and report. The CLI accepts `--save-model` for deployment on compatible inputs.
Torch seeds improve repeatability but do not guarantee bitwise agreement across
hardware or package versions.

## Architecture and data contract

- `data_pipeline.py`: CSV validation and one graph per scenario.
- `gnn_clean.py`: architectures, scenario grouping, training, checkpoint selection,
  evaluation, and command-line entry point.
- `app_gnn_streamlit.py`: training controls, progress, source topology and feature
  inspection, validation history, and held-out/baseline comparisons.
- `create_graph_dataset*.py`: optional exports of validated graph objects.

The voltage input requires `bus_scenarios.csv` columns `scenario`, `bus`,
`load_MW`, `p_inj_mw`, and `voltage_class`, plus `edge_scenarios.csv` columns
`scenario`, `from_bus`, `to_bus`, and `in_service`. Bus IDs must be unique within
a scenario; branch endpoints and scenario IDs must match the bus table. Node
predictors are source load, source active-power injection, and active incident
branch count. Supplied `voltage_class` integers 0–4 are preserved exactly.

Thermal input requires `edge_scenarios.csv` columns `scenario`, `from_bus`,
`to_bus`, `in_service`, `x_pu`, `length_km`, and `thermal_class`. Line predictors
include source reactance and length. The hash-identified bundled dataset also supplies source endpoint load and injection for each scenario. Other custom CSVs use their declared contract. Supplied `thermal_class` integers 0–3
are preserved exactly. Every scenario needs at least one active line.

Missing/non-finite required values, duplicate bus IDs, unknown branch endpoints,
unknown equipment status, and fractional/out-of-range class IDs cause explicit
errors. Values are not silently replaced with zero. Status must be `True`/`False`
or `1`/`0` (case-insensitive text is accepted).

### Topology policy

Only rows explicitly marked `in_service=True` belong to the active graph. The
bundled edge CSV contains two matching blocks per scenario with reversed endpoints. The loader checks the published file digests and verifies every mirrored field (including matching missing values) before using the first block. This gives 173 branch records per scenario across 166 endpoint pairs. Of 34,600 paired records across all scenarios, 388 are open and 34,212 are active. Parallel records remain distinct. Arbitrary external CSVs retain their original record multiplicity. `--legacy-demo` replays the earlier representation for comparison. No source case or CSV was rewritten.

Each active branch has message edges in both directions. Parallel branches remain
parallel in the bus graph and each contributes to the incident branch count.
Thermal graphs use one node per active line, linking lines that share a bus in
both directions; duplicate adjacency links are removed. Isolated nodes remain in
the graph. Artificial self-loops are not added to source topology (individual
neural-network layers may apply their own self-connection convention). The
NetworkX topology preview collapses parallel visual edges, while model input
retains the bus graph's branch multiplicity.

### Evaluation policy

At least five distinct scenarios are required. A seeded split assigns complete
scenario groups to approximately 60% training, 20% validation, and 20% testing;
repeated copies carrying the same scenario ID stay together. For the 200 bundled
scenarios this is 120/40/40. This is a random scenario split, **not** a temporal
split or a holdout of entire grid topologies. Related scenarios need a shared
group ID if they must stay together.

The new pipeline fits normalization and inverse-frequency class weights using
training nodes only. Normalization is stored in model buffers, so direct model
inference takes the same source feature values as training. No source graph is
modified in place. Validation loss selects the checkpoint; that checkpoint is
restored before a single final test evaluation. Loss aggregation accounts for
node/class weights across batches. Missing training classes are reported. Macro
F1 and confusion matrices include all declared classes, including unsupported
ones; inspect class support before interpreting a score.

The `auto` option fits a GCN and a residual GraphSAGE candidate and selects between them on validation loss. The per-entity comparator learns the most frequent class for each training bus, branch ID or demo corridor. Unknown identities fall back to the global training mode. The fixed-grid comparator pools parallel demo rows by unordered bus endpoints because the source lacks circuit IDs. Metrics shown as test results are no longer taken from the last
validation epoch. Changing UI mode, training settings, or source-file revision
clears the previous experiment's results. Repeated architecture/parameter
selection against the test report uses up its independence: use separate external
data for a final generalization claim. Starting another training attempt also
clears the prior results; if that attempt fails, no previous metrics or report
are shown as its output.

## Important limitations of the bundled data

`bus_scenarios.csv` contains negative standardized values in its `voltage` column;
`edge_scenarios.csv` also contains preprocessed quantities. The generating scaler,
physical inverse transform, and authoritative label threshold definitions are not
available with these files. The app therefore shows **source values and source
class IDs**, without assigning physical pu/MW/km/% units or regulatory meanings
to them. The historical `voltage_to_class` helper is retained for callers with
raw positive finite voltage in pu, but is not used to relabel these CSVs. Its
five demonstration bins are not verified engineering criteria.

Direct targets (`voltage`, `loading_percent`) and voltage-derived features are
excluded from predictors. However, train-only normalization here cannot undo or
establish the independence of unknown upstream preprocessing. Thus scores remain
exploratory, even with disjoint scenario IDs. Feature availability before a
contingency is also not established by the bundled provenance.

The legacy thermal features were reactance and constant zero source length. Corrected demo graphs add the two endpoint buses' source load and active injection. Available metadata cannot establish whether those values were scheduled before the study. The four thermal classes retain their original encoding. Independent physical studies use known pre-solve schedules and explicit limits.

The original `.pt` artifacts are preserved but are not automatically loaded by
training or the app. Pickled graph artifacts can execute code when loaded; use
only artifacts whose origin you trust. Optional export commands create new v2
files and refuse to overwrite existing paths:

```sh
.venv/bin/python GNN/create_graph_dataset.py --output /tmp/voltage_graphs_v2.pt
.venv/bin/python GNN/create_graph_dataset_thermal.py --output /tmp/thermal_graphs_v2.pt
```

The older notebooks and `generate_dataset.py` implement historical experiments with different schemas. The legacy writer now requires an explicit new directory. Use the AC or IEEE workflow above to generate physical benchmark data.

## Verification

No new test dependency is needed beyond the application requirements:

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s GNN/tests -v
.venv/bin/python -m compileall -q GNN
```

Tests cover preserved source labels, exclusion of target features,
active/undirected topology, parallel lines, isolated buses, malformed data,
disjoint scenario groups, training-only scaling, source immutability, restoration
of the selected checkpoint, batch-independent evaluation loss, all five classifier
architectures, all three Streamlit launchers in both modes, rejection of missing
class columns even when `alarm_flag` exists, actual training, retained metrics
after topology selection, and clearing stale results on a mode switch.
They also exercise a successful run followed by a failed retry, portable checkpoint round trips, optional history blending, physical error calibration and the Streamlit feeder screen. Installing the AC dependency enables the power-flow integration tests.

## Traceable raw study data

The optional raw path reads a separate directory with both scenario CSVs and
`study_manifest.json`. It never changes or retrofits the bundled demo data.

```sh
.venv/bin/python GNN/gnn_clean.py --mode thermal --data-dir /path/to/raw-study \
  --require-traceable --epochs 100 --report /path/to/new-evaluation.json
GNN_DATA_DIR=/path/to/raw-study .venv/bin/python -m streamlit run GNN/app_gnn_streamlit.py
```

`GNN_DATA_DIR` requires the manifest. Without it, the app keeps its existing demo.
A manifest found beside any CSV input is always checked, even without the flag.
Malformed, incomplete, stale-hash or unconverged data fail explicitly.

The manifest contract is:

| Field | Required value or content |
| --- | --- |
| `schema_version`, `data_kind` | `1`, `raw_physical` |
| `dataset_id`, `source` | Nonempty source identity |
| `feature_availability` | Object with `role: pre_study_inputs` and a nonempty `description` of predictor availability |
| `preprocessing` | `none`; input must contain unscaled physical quantities |
| `source_hashes` | SHA-256 for exactly `bus_scenarios.csv` and `edge_scenarios.csv` |
| `units` | `load_MW`/`p_inj_mw`: `MW`; `load_Mvar`/`q_inj_mvar`: `Mvar`; `voltage_pu`/`x_pu`: `pu`; `length_km`: `km`; `flow_mva`/`normal_rating_mva`/`emergency_rating_mva`: `MVA` |
| `class_thresholds` | Four increasing positive `voltage` limits in pu and/or three `thermal` limits in percent for the selected mode |
| `criteria_source` | Origin of the supplied classification criteria; no regulatory criteria are assumed |
| `scenarios` | Object keyed by every CSV scenario ID (as a string) |

Each scenario declares `source_case`, `source_case_sha256`, `split_group_id`,
`topology_assumptions`, `load_dispatch_assumptions`, `solver_version`, timezone-aware
`executed_at`, `solver_converged: true`, `condition` (`pre_contingency` or
`post_contingency`), `contingency_definition` (explicitly `none` for a base case),
and `rating_basis` (`normal` or `emergency`). Related studies must share a
`split_group_id`; at least five distinct groups are required. These groups, not
individual scenarios, determine the train/validation/test separation.
Predictors must be scheduled/scenario inputs available before running the study.
Post-solve injections or other outcome-derived measurements are rejected when
declared as such; metadata cannot authenticate how those values were produced.

Raw bus rows add `load_Mvar`, `q_inj_mvar`, and (for voltage mode) `voltage_pu` to
the existing schema. Raw edge rows add unique per-scenario `branch_id`,
`normal_rating_mva`, `emergency_rating_mva`, and (for thermal mode) `flow_mva`, the
nonnegative maximum terminal apparent power. Both ratings must be positive;
unrated elements require an explicit source-data policy before using this path.
Labels are checked against the supplied thresholds: class 0 is below the first
limit, equality belongs to the higher class, and the last class is at/above the
last limit. Thermal percentages use `100 * flow_mva / selected_rating_mva`.
Disagreeing labels stop loading; they are never silently replaced.

Raw thermal predictors include reactance, length, each endpoint's load MW/Mvar
and net injection MW/Mvar, and the selected MVA rating. Actual line flow, loading
percent and labels remain excluded. This adds scenario information but does not
claim that local endpoint inputs fully determine network flows. Raw voltage predictors also include scheduled load and net reactive injection in Mvar. Open-line exclusion follows the existing documented policy.

Reports carry the manifest/hash, source hashes, split groups, feature list and
normalization. The UI exposes the manifest. These checks establish consistency
of declared data; they cannot authenticate the case files, solver run, independence
of study families, or feature availability. The raw import contract tests use synthetic two-bus fixtures. Public solver benchmarks use their own case-specific schemas, units and criteria.
