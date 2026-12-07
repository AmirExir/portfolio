# Power Grid GNN engineering evaluation

Measured on December 5, 2026, on an arm64 Mac CPU. The feeder model learns useful corrections to voltage and loading on a known system. Moving the same weights to a different feeder can produce large errors. The transmission experiments expose a different limitation: model scores cover only operating points with usable AC solutions.

## What the original project learns

Both bundled CSVs cover 200 scenarios on the same 118 bus IDs. Each scenario contains 346 directed rows in two matching, reversed blocks. Counting one observation per pair yields 173 branch records across 166 endpoint pairs. Between 170 and 172 records are active in a scenario. Four buses have no incident branch record anywhere in the supplied data. Circuit identifiers and a traceable source case are missing, so the 173 records cannot establish a complete transmission inventory. Power-flow quantities in these CSVs were transformed upstream, and the physical class boundaries are unknown.

| Held-out source classes | Legacy GCN | Corrected data, GCN | Validation-selected GNN | Equipment history alone | Optional GNN/history blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bus voltage, macro F1 | 0.5812 | 0.5473 | 0.8945 | 0.9485 | 0.9485 |
| Branch thermal, macro F1 | 0.3583 | 0.5131 | 0.7934 | 0.8085 | 0.8410 |

All columns use the same 120/40/40 scenario assignment, seed 42, and the trained models use batch size 16 and 40 epochs per candidate. There are 4,720 distinct held-out bus observations and 6,839 active branch observations after pairing. The old representation counted both ends of the same thermal record. The corrected thermal inputs include endpoint load and injection. The residual GraphSAGE architecture preserves local features alongside learned neighbor information. Source length is constant zero throughout this dataset.

The equipment baseline learns the most common class at a training bus or two-terminal corridor, pooling parallel demo records. On the 190 test bus observations that changed from their usual class, the GNN got 59 right. The validation-selected voltage blend used 100% history and got none right. The thermal blend improved aggregate macro F1 but detected the correct class in 32.3% of 399 changed observations, compared with 37.1% for the GNN alone. These are repeated benchmark comparisons on known assets. A utility's future operating period requires independent evaluation. [Fixed-grid classifier and inference contract](INFERENCE.md)

## Larger balanced feeder

The 320-bus Oberrhein benchmark has 181 source lines, 143 two-winding transformers, 322 switches, 147 loads, 153 static generators and two external-grid sources. Six switches open line terminals. The AC solver retains the source network, and the GNN scores 175 through-connected lines plus 143 transformers. The 110/20/0.4 kV model includes LV secondary terminals. It omits individual LV laterals and service drops. [Equipment inventory, ratings and source references](AC_BENCHMARK.md)

The first experiment used 180 independent operating points per case. A local residual GNN trained on the 320-bus case missed 298 of 4,050 bus voltage excursions and 15 of 1,080 branch overloads. A model trained only on the independent 15-bus CIGRE case missed 1,048 of those 1,080 overloads. That result motivated a second training stage that uses information about load and generation across the whole operating point. The follow-up used **240 newly generated operating points per case**, independent generator seeds and a new split seed. Its local-only comparator and final model were scored on identical, untouched test cases after validation chose the checkpoints.

| 320-bus follow-up, 48 held-out scenarios | Radial estimate | Local GNN correction | GNN with grid-wide context |
| --- | ---: | ---: | ---: |
| Voltage mean absolute error (pu) | 0.01274 | 0.00324 | 0.00171 |
| Missed voltage excursions / 4,115 | 1,874 | 344 | 76 |
| False voltage alarms | 0 | 170 | 133 |
| Thermal mean absolute error (percentage points of rated current) | 2.483 | 0.274 | 0.195 |
| Missed overloads / 1,001 | 532 | 17 | 11 |
| False overload alarms | 0 | 21 | 15 |

There were 15,360 bus and 15,264 branch test observations. Point-prediction recall was **98.15% voltage** and **98.90% thermal**. For comparison, the separately trained binary GNN classifier missed 112 voltage excursions and zero overloads, with 628 and 305 false alarms respectively. The continuous prediction also gives the engineer the size of a predicted excursion.

The residual models used 144 training, 24 validation, 24 calibration and 48 test scenarios. A review interval used the empirical maximum absolute error in each calibration scenario, targeting 90% whole-scenario coverage separately for each task. The 320-bus radii were 0.00906 pu and 2.488 loading percentage points. Reviewing intervals that crossed a limit caught every test violation while flagging 36.5% of bus observations and 7.7% of branch observations. The observed whole-scenario coverage was 44/48 and 45/48 respectively. On CIGRE thermal the corresponding coverage was only 37/48. Equipment observations within a scenario are correlated. These figures cannot certify a miss probability for utility operations.

With no target-grid training, the CIGRE model caught just **26 of 1,001** overloads on the 320-bus test set. Moving from the related 179-bus Oberrhein representation caught 988 but raised **3,928 false alarms**. The public inference path checks the case hash and accepts only the trained representation. Manually supplied schedules are marked for AC review. The optional AC solve can verify each reported value. [Feeder workflow](AC_BENCHMARK.md)

**Runtime on this Mac.** Repeatedly loading two checkpoints and their case for a single operating point took 550 ms median, compared with 281 ms for loading a fresh case and solving AC. Profiling showed that case initialization dominated. The batch API now loads the case once, produces both result tables and shares one AC solve if verification is requested. For 100 schedules, producing both GNN tables took **694 ms total including initial loading**, with a median of **3.05 ms per operating point**. The warm AC solution plus reference extraction took **13.35 ms median**. Every batch prediction and decision flag matched the individual-call result. The timings used one CPU thread, no Numba, and excluded Python startup, CSV writing and UI rendering. [Timing protocol](AC_BENCHMARK.md)

**A full year of hourly dispatch.** On the same 320-bus grid, frozen checkpoints scored all 8,735 complete hours of 2019 using German national load and solar measurements to scale 147 modeled loads and 153 modeled PV generators. All 8,735 AC solutions converged. Another 25 hours lacked the required solar-capacity observation. The source was an independent time series, with the preceding year's peak used to normalize demand. The reference voltages and loadings come from the feeder simulation.

| 2019 hourly AC references | Actual violations | GNN detected | Misses | False alarms | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bus voltage | 753,037 | 738,313 | 14,724 | 23,315 | 96.94% | 98.04% |
| Branch thermal | 94,617 | 91,945 | 2,672 | 1,895 | 97.98% | 97.18% |

Voltage MAE was 0.00129 pu and loading MAE was 0.143 percentage points. Applying the preexisting review bands caught every AC violation in this run and flagged 299,572 normal bus-hours and 31,599 normal branch-hours for review. The year took 158.4 s including 17.0 s for both screens and 133.9 s for the independent AC references. Each device of a given type followed the same regional profile. This exercises seasonality and nighttime PV, while individual customer diversity and spatial weather still require independent validation. [Chronological study and monthly results](CHRONOLOGICAL_FEEDER.md) · [Open Power System Data source, 2020-10-06 release](https://data.open-power-system-data.org/time_series/2020-10-06/)

## IEEE transmission and stability

The transmission benchmark applies the ERCOT Planning Guide absolute voltage bands as numerical references on the IEEE cases' buses above 100 kV. Intact and sampled line-opening cases sharing an operating point stay in one split. Each report records failed or incomplete solves. The distribution experiments above use separate, explicitly chosen all-voltage-level study limits. [Criteria, applicability and detailed results](ERCOT_CRITERIA.md)

| IEEE case | Accepted AC solves / attempted | Held-out bus excursions detected | False alarms | GNN / bus-history macro F1 |
| --- | ---: | ---: | ---: | ---: |
| RTS-24 | 117/120 | 108/111 | 28 | 0.919 / 0.609 |
| IEEE 118 | 116/120 | 25/26 | 5 | 0.946 / 0.497 |
| IEEE 300 | 55/120 | 349/371 | 104 | 0.908 / 0.926 |

IEEE 300 had 62 nonconvergences and three incomplete voltage solutions. Only 221 buses exceeded the kV cutoff. Both IEEE 118 and IEEE 300 contain placeholder 9,900 MVA ratings, so there are no thermal accuracy claims for them. RTS-24 provides usable continuous ratings. Its original load profile produced zero intact overloads. A separate randomized redispatch challenge produced genuine overloads without changing any rating.

The larger transmission test used **ACTIVSg2000**, a 2,000-bus, 3,206-branch synthetic network on the Texas footprint. Replaying its published voltages reproduced all four terminal MW/Mvar flow components within 0.011 MW or Mvar. The first end-to-end study, including case conversion, AC solves, training and evaluation, took 180 s on CPU. Of 160 intact and sampled line-opening attempts, 115 had accepted AC solutions. On the 1,551 buses above 100 kV, the GNN detected 1,169 of 1,270 held-out voltage excursions with 6,281 false alarms (92.05% recall, 15.69% precision). Same-bus history had higher macro F1 and detected only 14.65% of excursions. There were zero overloads among 182,742 eligible intact branch observations; the first profile supplied no positive thermal examples. [Source and conversion checks](ERCOT_CRITERIA.md) · [Texas A&M case description](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000/)

**2,000-bus follow-up.** The improved model starts with the known intact AC base-case voltage and the change in scheduled load and generation. These inputs are available before solving each new operating point. On a new draw, 135 of 160 attempts produced accepted solutions. Both models used the same training data and the same 25 held-out cases. At decision thresholds selected on validation to target at least 90% recall, adding the base-case context **cut false alarms from 2,121 to 928 and misses from 37 to 17**. Held-out recall rose from 92.3% to 96.5%, precision from 17.3% to 33.3%, and macro F1 from 0.631 to 0.741. The unadjusted base voltage detected 64 of 481 excursions with 11 false alarms. Even the improved GNN generates about two false alarms per true alert at this operating point.

An independent replay reproduced the selected 2,000-bus checkpoint's held-out confusion matrix and validation cutoff. On one new line-opening scenario, the saved model flagged 67 buses. A separate AC solve confirmed 35 alerts and identified eight missed excursions. Scores for all 1,551 eligible buses were identical with AC verification on and off. The [saved voltage model](runs/reference/ieee/activsg2000-prior-voltage.gmodel) and [prediction instructions](ERCOT_CRITERIA.md#reuse-the-selected-activsg2000-checkpoint) are available in this workspace.

**2,000-bus thermal follow-up.** A wider, intact redispatch profile kept equipment ratings and topology fixed. It produced nine thermal overload observations in the initial 96-draw feasibility study. A separate 600-point experiment accepted 365 AC cases after convergence, generator capability and nodal balance checks. Among these, 29 operating points had 66 overloads across 26 distinct branches. Five accepted cases also kept every monitored transmission voltage inside the intact band. None of those five had an overload.

| 73 held-out operating points, 234,038 rated branch observations | Detected / 12 actual | False alarms | Misses | Precision |
| --- | ---: | ---: | ---: | ---: |
| GNN, validation-selected cutoff | 10 | 288 | 2 | 3.4% |
| DC transfer change with fixed AC base flows, validation-selected cutoff | 9 | 2 | 3 | 81.8% |
| Same physical estimate, flag above 100% of rating | 7 | 0 | 5 | 100% |
| Most frequent training class for each branch | 0 | 0 | 12 | undefined |

**Continuous transmission loading.** On those same 73 dispatches, learning signed corrections to the DC terminal estimates cut loading MAE from 0.531 to 0.211 percentage points. A branch-specific linear correction alone reached 0.214. At the physical threshold of 100% the selected model caught 9 of 12 overloads with zero false alarms. At its validation-selected review threshold it caught 12 with one false alarm. [Paired regressors, independent replay and fresh-seed confirmation](ACTIVS_RESIDUAL.md)

The earlier binary GNN found a correct overloaded branch in all seven positive test groups and raised at least one false alarm in 38 of 66 negative groups. The validation-selected physical approximation identified six positive groups and raised alerts in two negative groups. Its average precision was 0.946 against 0.587 for the classifier. Seven independent positive operating groups place a practical limit on any claim of reliability. Each held-out overload occurred in a case with at least one voltage excursion. [Thermal study, criteria and reproducible comparison](ACTIVS_THERMAL.md)

The initial RTS-24 thermal challenge detected all three held-out overload observations with six false alarms. A larger repeat used 2,000 new operating groups, seed 314159, 60 epochs per candidate, and both intact and single-line-opening studies. Of 4,000 attempts, 3,487 had solved slack P or Q outside the case capability, 127 did not converge and 56 had incomplete voltage solutions. The 330 accepted solutions included 192 intact cases and 68 intact overload observations. In the **38 held-out intact scenarios**, the model caught **11/11 overloads with 14 false alarms**, giving 44% precision. This sparse challenge supports further testing on independently sampled high-loading scenarios. It cannot establish dependable recall under emergency ratings. Full dispatch and AC rejection rules are in the [IEEE study guide](ERCOT_CRITERIA.md).

The stability study used ANDES on a public 10-bus Kundur case. All six monitored 230 kV buses returned to 0.90 pu within 0.459 s after the illustrative fault cleared. Halving the time step changed the slowest sampled return by 0.00041 s. The weakest oscillatory mode of the intact equilibrium in the 0.2–2 Hz band had 3.43% damping at 0.647 Hz. These are time-domain and eigenvalue calculations. The GNN has no dynamic-stability training target. No PSCAD EMT model or run was available. [Dynamic case, disturbance, time traces and source](DYNAMICS.md)

## Unbalanced distribution

The public IEEE 13-node OpenDSS feeder compiles to 16 named buses and 41 energized phase nodes, including the source and regulator terminals. The case contains mixed-phase lines, wye/delta loads, capacitors and three regulating controls. All 240 sampled conditions solved with controls active. At 120% uniform load, phase C ranged from 0.94634 to 1.06846 pu. The study's 0.95–1.05 pu band is a numerical reference for this feeder.

On 48 held-out operating points the phase GNN detected **155/178 voltage excursions** with 25 false alarms and 0.00218 pu MAE. A train-only ridge regression using the scheduled dispatch detected **167/178** with 12 false alarms and 0.00192 pu MAE. The simpler model was more accurate on this fixed feeder. These trials extend phase-voltage and regulator coverage. They supply no phase-specific thermal or protection-performance validation. [Unbalanced study and reproducible source](UNBALANCED_FEEDER.md)

## Engineering strengths and qualification gaps

Equipment coverage differs by workflow. The following distinctions matter when applying a model to a new study.

| Workflow | Equipment and controls in the reference calculation | What the fitted model can screen |
| --- | --- | --- |
| Balanced distribution | Lines and cables, two-winding transformer impedances and fixed taps, switches, source voltages, and scheduled load and static generation | Bus voltage and rated loading of through-connected lines and transformers at the trained topology. Open terminals are excluded from the thermal prediction table. |
| Unbalanced distribution | Phase-coupled lines, wye and delta loads, regulator transformers, three active regulator controls and two capacitors | Phase voltage under changing demand and regulator response. Inputs use scheduled powers and a fixed reference. Final taps and phase-specific thermal margins are outside the prediction target. |
| Meshed transmission | IEEE and synthetic cases with generator voltage control, branch flows, line openings and source shunts where present | Voltage on eligible buses. Intact thermal labels use maximum apparent power at either terminal and a documented continuous MVA rating. An ordinary two-terminal impedance in ACTIVSg2000 supplies no evidence of learned tap-changer behavior. |
| Dynamic reference | Four synchronous machines with exciters and governors in the public Kundur model | The simulator measures recovery and oscillatory modes. Training and evaluation of a dynamic predictor remain open. |

| Strength now demonstrated | Remaining qualification question |
| --- | --- |
| Train-only normalization, grouped splits, validation-selected models and independently calibrated feeder intervals | How often are new seasonal, topology, dispatch and equipment-control regimes missed in an independently held-out utility study? |
| Separate loss and error measures, confusion counts, failure accounting, solver and case metadata | Are misses acceptable near each utility-specific limit, and what solver-review workload can planners support? |
| Physical loads/dispatch and equipment ratings, explicit switch status and transformer semantics, and phase-voltage/regulator tests on a separate unbalanced feeder | Three-winding transformer screening, neutral loading, active inverter controls, protection, storage dispatch, dynamic thermal ratings and coordinated transmission/distribution operation require additional data and validation. |
| Replayable numeric checkpoints, case checks, label-free inference, exported entity results and optional AC verification | Field deployment still needs independent model and security review, operating-data integration, access control, monitoring and a release owner. |

Commercial acceptance needs agreed tolerances for misses and false alarms, a defined workload and hardware budget, and independent utility reference cases. ThinkLabs reports a Southern California Edison study of about 120 distribution circuits over three years of hourly forecasts. EPRI describes GCN/GAT evaluation using PMU measurements, topology and contingency definitions to estimate voltage, frequency and rotor-angle responses. The inputs and outputs in those studies differ from this project's public-case experiments. A head-to-head claim requires predictions on the same cases, criteria and operating hours from each system. [ThinkLabs/SCE study](https://thinklabs.ai/case-studies/sce-energization-studies) · [EPRI presentation at NERC, slides 25–28](https://www.nerc.com/globalassets/our-work/workshops/2025_msa_presentations.pdf#page=144)

## Reproduce the follow-up

From the repository root, with the packages listed in the [run guide](README.md), use a fresh output path.

```sh
.venv/bin/python -m GNN.run_ac_study --cases cigre_mv mv_oberrhein_mv mv_oberrhein \
  --scenarios 240 --epochs 60 --study-seed 1801 --fit-seed 184 --threads 1 \
  --output /tmp/feeder-confirmation
OMP_NUM_THREADS=1 .venv/bin/python -m GNN.ieee_benchmark --case case24_ieee_rts \
  --profile redispatch --groups 2000 --epochs 60 --seed 314159 \
  --report /tmp/rts24-confirmation.json
```

Full reports and trained packages for this workspace are under `GNN/runs/reference/`. The `feeder/` directory contains the six feeder checkpoints, classifier metrics, split assignments, calibration settings, source digests and transfer scores. The `bundled/`, `ieee/`, `phase/` and `dynamics/` directories hold the other experiments. `ieee/replay/` contains the reproduced 2,000-bus fit and fresh predictions, and `criteria/` holds the governing source documents. These local artifacts are Git-ignored. Reproduction commands appear in the [classifier guide](INFERENCE.md), [IEEE guide](ERCOT_CRITERIA.md), [unbalanced feeder guide](UNBALANCED_FEEDER.md) and [dynamic guide](DYNAMICS.md).
