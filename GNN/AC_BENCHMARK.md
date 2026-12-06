# Reproducible balanced AC feeder studies

This benchmark trains bus voltage and branch thermal screens against converged Newton–Raphson AC power flows on public distribution test networks. Each sample is one complete operating condition on an intact, fixed topology. Its labels, units and features are independent of the original 118-bus CSV classification experiment.

## Reproduce a study

From the repository root, install the GNN and optional solver requirements into the same Python environment. The solver version used for these cases is pandapower 3.2.1.

```sh
.venv/bin/python -m pip install -r GNN/requirements.txt -r GNN/requirements-ac.txt
.venv/bin/python -m unittest GNN.tests.test_ac_benchmark -v
.venv/bin/python -m GNN.run_ac_study --cases mv_oberrhein mv_oberrhein_mv cigre_mv \
  --scenarios 160 --epochs 40 --study-seed 71 --fit-seed 42 --threads 1 \
  --output /tmp/gnn-ac-study-results
```

The runner requires a new results directory. To reuse identical solved examples across models or seeds in one process, keep the returned study object.

```python
from GNN.ac_benchmark import generate_study
from GNN.gnn_clean import train_gnn_multi_graph

study = generate_study('mv_oberrhein', scenarios=160, seed=71)
model, history = train_gnn_multi_graph(study.graphs['thermal'], epochs=40, seed=42)
```

`study.metadata` records source and generator SHA-256 digests, solver and NumPy versions, UTC run time, solver options, feature order, scenario IDs, RNG specification, scenario scaling factors, convergence, equipment counts and criteria. For Oberrhein, the case hash identifies the packaged data file. For CIGRE, it identifies the packaged source file containing the network factory called with `pv_wind`. Recreate each local setpoint with the recorded seed, sample index and original source table order. Changing the list order for `--cases` changes the per-case seed, which the runner records in `run.json`.

## Source cases and equipment

| Case | Buses | Nominal kV | Lines scored / source | Two-winding transformers scored / source | Closed / open switches | Loads | Static generators | External grids |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv_oberrhein` | 320 | 110, 20, 0.4 | 175 / 181 | 143 / 143 | 316 / 6 | 147 | 153 | 2 |
| `mv_oberrhein_mv` | 179 | 110, 20 | 175 / 181 | 2 / 2 | 316 / 6 | 147 | 153 | 2 |
| `cigre_mv` | 15 | 110, 20 | 12 / 15 | 2 / 2 | 5 / 3 | 18 | 9 | 1 |

The two Oberrhein cases share the MV feeder design. The 320-bus case models 141 additional MV/LV transformers and their secondary buses. Transfer between these resolutions measures sensitivity to aggregation. The CIGRE MV case is a different benchmark feeder with PV and wind generation. Its small number of equipment observations makes rare-event recall sensitive to a few misses. [Oberrhein source documentation](https://pandapower.readthedocs.io/en/v3.2.1/networks/mv_oberrhein.html) · [CIGRE source documentation](https://pandapower.readthedocs.io/en/v3.2.1/networks/cigre.html)

The simulator retains source cable/line charging and series impedance, transformer impedances, phase shifts and fixed tap settings, external-grid voltage setpoints, load and static-generation P/Q, switch states and source ratings. Six Oberrhein lines and three CIGRE lines have an open terminal switch. The message graph represents through-connections and the thermal table scores that same set. Pandapower retains the original switches and may model charging at an energized open-ended line. Device IDs retain the source type and index so line and transformer records remain distinct.

## Operating assumptions and labels

For each scenario, the generator draws a common load factor uniformly on [0.2, 1.1] and generation factor on [0, 1]. Each individual load and static generator receives an independent [0.85, 1.15] multiplier. Static-generator scaling is capped at 1, and the same multiplier applies to P and Q at each device. Oberrhein uses the source load configuration, 0.98 load power factor and unity static-generator power factor. CIGRE retains its supplied P/Q ratios. Sampling is independent across scenarios with fixed case topology and external-grid setpoints. These stress factors are experiment inputs. They have no estimated operating probability.

AC labels use double-precision solver results. One failed or unserved scenario aborts generation with its case, seed and index. DC angle initialization accommodates the modeled transformer phase shifts. A positive class means one of the following conditions holds.

- **Bus voltage** is below 0.95 pu or above 1.05 pu. Both equality values are inside the study band. The band is a benchmark choice applied at every voltage level. The output retains continuous voltage so an auditor can distinguish high from low events.
- **Line thermal loading** exceeds 100%. The reference percentage is `100 × max(I_from, I_to) / (max_i_ka × df × parallel)` using terminal current magnitudes in kA and the modeled continuous current rating.
- **Transformer thermal loading** exceeds 100%. For each winding the reference calculation is `100 × sqrt(3) × I_kA × rated_winding_kV / (sn_mva × parallel × df)`. The larger winding percentage determines the equipment label.

Current ratios are independently recomputed and checked against `res_line.loading_percent` and `res_trafo.loading_percent`. These runs use normal continuous case ratings. No emergency rating or post-contingency clearing time is available in the study. Dates and case IDs identify simulations, not grid telemetry.

## Information available before solving

A graph node represents a bus in voltage mode or a through-connected line/transformer in thermal mode. Bus adjacency is bidirectional. Branch nodes are adjacent when they share a terminal bus. Bus features include nominal voltage, slack status, degree, local load and generation P/Q, downstream net P/Q and a radial voltage estimate. Branch features include equipment type, impedance, nominal capacity, effective tap ratio in feeder direction, downstream net P/Q, estimated terminal voltages and estimated utilization. A line's nominal capacity in MVA here is a unit conversion at its nominal voltage. The reference line label uses measured terminal current from the AC solution.

The pre-solve baseline sums scheduled net load from leaves toward each slack. An outward traversal estimates child voltage from parent voltage and the fixed tap ratio, subtracting the first-order drop `r × P + x × Q`, where `r` and `x` are on a 1 MVA per-unit base. Nominal branch utilization is `100 × hypot(P, Q) / nominal_capacity_mva`. The approximation omits losses, charging currents and voltage-dependent conversion from apparent power to current. These differences supply a meaningful target for a fitted correction. Both the estimate and every predictor are built before each AC solve. Solved magnitudes, currents and loading are reference outputs only. A deterministic two-bus constant-PQ test independently checks voltage, current and these approximations against an analytical solution.

## Scope of validation

Applicable graphs have a single regulating slack per energized radial tree. The generator rejects meshes and parallel conducting paths for the radial approximation. The present experiments cover fixed source topology, intact conditions, static PQ schedules and balanced steady-state voltage magnitudes and current ratings. Three-phase imbalance, neutral conductors, protection, controllable inverter functions, tap control, switched shunt control, three-winding transformers, meshed transmission, outages and time-dependent conductor temperatures require distinct models and validation. The 0.4 kV buses terminate at the substation in the larger case. They do not model individual secondary laterals or service drops.

An evaluation on additional operating points of one case measures interpolation within its chosen stress distribution. An independently generated operating sample from the nested Oberrhein representation or the CIGRE case tests domain transfer. Evidence for a customer's current system would require its versioned topology, ratings, tap and control data, scheduled operating points, criteria, and independent reference solutions for that system.

## Score a fresh operating point

In AEGLab, open the **Oberrhein 320-bus distribution network** or **CIGRE medium-voltage feeder** and choose **GNN screening**. Edit load or static-generator MW/Mvar and service status in Equipment. **Run GNN on working case** reads those edits and applies the original device scaling. The screen requires the source file fingerprint, the original feeder configuration and a matching checkpoint. It rejects edits to the network topology or regulated voltage setpoints. Each estimate addresses a source bus or a through-connected line or transformer. Unqualified branch types and open circuits have no GNN estimate.

The PyTorch selector lists the devices available to the Streamlit server. The GraphSAGE correction executes on the selected CPU, Apple Metal GPU or CUDA GPU. The radial estimate retains double precision on the host. **Verify against AC power flow** solves the same edited case with the AEGLab CPU Newton–Raphson engine and current study criteria. A successful run places the AC reference in Study results for the one-line. The two downloads identify units, criteria, source, working inputs, model, device and verification status.

On December 5, 2026 the nominal Oberrhein case converged on this Mac. Across 320 buses, voltage MAE was 0.0008835 pu for the GNN and 0.001602 pu for the radial approximation. Across 318 energized circuits, loading MAE was 0.09449 and 1.191 percentage points respectively. The maximum CPU-to-Metal differences were 2.57 × 10⁻⁹ pu and 4.77 × 10⁻⁷ percentage points. Both runs agreed on all violation flags. This one nominal dispatch had zero AC violations. The grouped held-out study covers stressed dispatches. Run `python -m unittest GNN.tests.test_aeg_gnn` to reproduce the same-dispatch and available-accelerator checks.

The study runner saves a physical correction checkpoint for each case and mode. Score a fresh independent public-case dispatch with either a seed and zero-based scenario index or a complete per-device CSV. Add `--verify-ac` to solve that same operating point after inference and attach the reference values and signed errors.

```sh
.venv/bin/python -m GNN.predict_radial \
  --model /tmp/gnn-ac-study-results/mv_oberrhein-voltage.gmodel \
  --case mv_oberrhein --seed 302 --scenario-index 3 --verify-ac \
  --output /tmp/gnn-ac-independent-voltage.csv
```

For a scheduled dispatch, pass `--dispatch-csv` in place of `--seed` and `--scenario-index`. Required columns are `entity_id`, `p_mw`, and `q_mvar`. Supply one row per source load and static generator, identified as `load:<source index>` or `sgen:<source index>`. Supply final scheduled powers. Positive MW denotes consumption for a load and generation for a static generator. Reactive power follows each device's corresponding load or generator sign convention. Unknown, duplicate or missing devices, negative MW and nonfinite values stop scoring. The CSV affects only a private in-memory case instance. User schedules can differ from the power factors and per-device scaling ranges in training.

Outputs identify each original bus or through-connected branch and include its radial estimate, corrected prediction, point violation flag, review flag, review-band radius, model and source hashes, optional dispatch-file digest, and execution time. Voltage is in pu, thermal loading is percent of the continuous current rating, and thermal prediction error is in percentage points. A review flag marks a calibrated interval that intersects a study violation. Insufficient calibration groups produce an unbounded interval and flag every entity. An `outside_physical_range` flag identifies nonpositive predicted voltage or negative predicted loading. The `pre_solve_requires_ac_review` column includes every such estimate, every interval that intersects a violation, and every externally supplied dispatch because calibration coverage for custom inputs is unverified. `calibration_applicability` identifies the input population. With `--verify-ac`, the final `requires_ac_review` additionally includes every violation confirmed by the AC reference. Use the pre-solve field to evaluate the original screen. The stated calibration coverage assumes additional independent scenarios from the training sampling process.

The checkpoint binds scoring to a source case and case digest. Both training and inference build inputs from the same scheduled powers and graph functions. Scoring uses no solved value for the requested point. The upstream Oberrhein loader performs one nominal case initialization during source loading. CIGRE loads without this nominal solve. `--verify-ac` explicitly solves the requested dispatch and checks its terminal-current results. Output is published atomically at a new path.

For a batch, give both case-matched checkpoints to `--model` and set `--count`. The CLI loads the source case and each checkpoint once, shares pre-solve features between targets, and streams rows to disk. Optional AC verification solves each dispatch once for both targets. The result identifies the target and retains the physical units in the column names. `training_run_split` distinguishes replay of known training, validation, calibration or test scenarios from a scenario ID external to that run.

```sh
.venv/bin/python -m GNN.predict_radial --case mv_oberrhein \
  --model GNN/runs/reference/feeder/mv_oberrhein-voltage.gmodel \
          GNN/runs/reference/feeder/mv_oberrhein-thermal.gmodel \
  --seed 20261205 --count 5 --verify-ac --output /tmp/five-feeder-studies.csv
```

### Streamlit feeder screening

Open **Feeder screen** from the sidebar of any existing GNN Streamlit launcher. The page reads local physical checkpoints under `GNN/runs/reference/feeder` by default. To use another completed study, set `GNN_SCREEN_DIR` to its output directory before starting Streamlit. Select a model, enter a seed and scenario index, and optionally select **Verify against AC power flow**. The result shows point violations, review-band flags, per-entity predictions and reference differences in physical units. The download includes the full-precision values and model, case and dispatch provenance. Changing any input clears the previous result. Custom complete device schedules are supported by the CLI.

### Reproduce the latency comparison

The timing benchmark uses the saved 320-bus voltage and thermal models on the same 100 dispatches as the AC solver. It times both predictions together, including pre-solve feature construction and flags, against one AC solve returning both quantities. It also times the actual separate `predict_feeder` calls with case/model reload, the Oberrhein loader's nominal solve and static topology setup, and the corresponding fresh-case AC path. Each sample verifies the warmed predictions, flags and AC references against the separately initialized paths. DataFrame creation is included for each one-shot call. JSON records the median and p95 wall times, package versions, source hashes and solver settings. Import, process startup, UI rendering and CSV writing are excluded.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m GNN.benchmark_feeder_latency \
  --checkpoints GNN/runs/reference/feeder --seed 6381 --scenarios 100 \
  --output /tmp/gnn-ac-latency.json
```
