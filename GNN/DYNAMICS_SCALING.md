# AEG Lab dynamics scaling

## What limits the interactive study

The 150-source-bus ceiling is an AEG Lab admission rule. In the original implementation, `git show 24727aea:GNN/aeg_specialist.py` shows the upload check alongside the 8 MiB per-file limit, single-thread math settings and 240 s subprocess timeout. The same commit introduced a second check in `aeg_dynamic_case.run_pair`, before `andes.load`. Commit `1662ef9e` documented the limit. Commit `da8fc841` retained it when separating fault validation and the shared worker. Neither those changes nor the recorded three-bus and Kundur studies establish a numerical breakpoint at bus 151. Protecting interactive resources is an inference.

The Streamlit form and the default adapter now share `check_interactive_size`. Both the web and Tk clients use `aeg_andes_worker.live_stability`, which requests states and enforces the timeout. The regular CLI follows this same bus limit. The server has no switch to opt into larger runs.

[ANDES 2.0.0 describes a 2,000-bus transient simulation](https://docs.andes.app/en/v2.0.0/about.html). That example supplies neither an adapter capacity guarantee nor an independent trace for these inputs. The repository's ACTIVSg2000 power-flow and GNN results do not establish dynamic behavior.

* The usual path runs intact-equilibrium eigenanalysis before the fault. [ANDES EIG](https://docs.andes.app/en/v2.0.0/_modules/andes/routines/eig.html) densifies the algebraic-by-state right-hand side, solves for the reduced state matrix, computes a dense eigensystem and solves for left eigenvectors. State count changes sharply with control models. Dense eigenvectors require quadratic storage and a full dense eigensolve generally costs cubic work in state count.
* Time-domain costs depend on network sparsity, the number of states and algebraic variables, step count and nonlinear iterations. [ANDES time series](https://docs.andes.app/en/v2.0.0/_modules/andes/variables/dae.html) normally store every state and algebraic variable before export. At 2,137 buses and 348 machines the standard output has 4,971 columns including time. At 1,441 samples, one float64 array alone takes about 54.7 MiB. Switching and step reductions can add samples. Raw solver history, unpacked arrays, CSV, repeated parsing, UI session storage and plotting are additional costs.
* File I/O and Python imports also count against the worker timeout. A reader can accept a case that is too expensive to solve or display.

## Engineering scope

Use a complete PTI 32/33 RAW on a positive finite system MVA and frequency base. The adapter uses the source operating point and solves AC again. See `raw_interchange._source_records`, `_check_subset` and `aeg_dynamic_case._check_dynamic_raw`. These require unique in-service buses connected to one swing, one online local regulator per PV or swing, constant-power load inputs, no embedded distributed generation, zero branch terminal shunts, and supported fixed two-winding transformers. Generator step-up transformers must be explicit. Populated switched-shunt, DC, FACTS and other unsupported sections fail. Branch statuses are checked after import. Source acceptance alone cannot certify every parameter.

For interactive studies the checked DYR subset is GENCLS or GENROU, with optional TGOV1 and EXDC2 (zero Switch). Records require slash termination, single-quoted model names, alphanumeric IDs, finite parameters of the expected count and exact machine keys. Embedded Toggle events, other control models, DLLs and snapshots cannot be substituted or silently dropped. The separate WECC full DYR fails at IEEEST. Selecting the packaged classical case is a different model choice.

The event is a single balanced bus fault at a positive time for 0.01–0.50 s, cleared to the intact network before a stop time up to 30 s. R and X must be nonnegative in pu on the RAW base, with at least one positive. The AC solve allows PV-to-PQ switching. During the disturbance both P and Q loads use 100% constant impedance at the solved voltage. A horizon shorter than ten seconds after clearing leaves recovery unassessed. Neither a short fault run nor intact modes establish compliance or stability for other disturbances.

## Offline experiment

The explicit `--offline-tds` option accepts only GENCLS without controllers. It retains model matching, AC convergence, the initial dynamic residual test, ANDES stability checks, the 1/120 s requested trapezoidal step and 1e-6 nonlinear tolerance. It omits eigenanalysis. The report marks it unrun and sets the modal results to JSON null. The offline trajectory includes the verified zero-time equilibrium. The default study retains its original sample grid and modal analysis.

The research limits correspond to the largest tested inventory, up to 2,137 buses, 348 machines, 3,156 lines and transformers combined, 1,248 loads and 480 fixed shunts. Each file is limited to 8 MiB. Before loading the engine, the adapter budgets `ceil(stop_s × 120) + 10` rows for all voltage magnitudes plus time. With `--include-states` it adds all bus angles and both rotor channels per machine. The 1,000,000-value ceiling limits a single float64 output array to 7.63 MiB. It does not bound process RSS or elapsed time. The direct CLI has no GUI timeout. At 2,137 buses the default 12 s horizon exceeds the budget even without states.

ANDES Output restricts stored x/y variables. The adapter maps selected columns back to device order. With `no_output`, ANDES clears history when its row limit is reached. The adapter explicitly stores the initial point and refuses a missing prefix, invalid voltages, unordered time, missing switching samples or early termination. It never coarsens the step or reports the remaining suffix as a complete study.

## Reproduction

Use an existing trusted Python 3.12 ANDES 2.0.0 environment with generated code. From the repository root, run one stage at a time with the following settings.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv-andes/bin/python
W=.venv-andes/lib/python3.12/site-packages/andes/cases/wecc
python3 -B -m GNN.tests.check_wecc_dynamics "$W" --copies 1 --preflight-only
"$PY" -B -m GNN.tests.check_wecc_dynamics "$W" --copies 1
```

Check the numerical errors and host memory before advancing to 2, 4, 8 and 12 copies. The harness prints the derived input hashes, counts, timings and process high-water RSS on macOS or Linux. Use a fresh process for a per-run peak. Preflight alone does not invoke ANDES or the independent solver. For a direct run with new output paths, use

```sh
"$PY" -B -m GNN.aeg_dynamic_case --offline-tds --include-states \
  --raw "$W/wecc.raw" --dyr "$W/wecc_gencls.dyr" --pycode-dir .venv-andes/pycode \
  --bus 2 --start 0.1 --duration 0.1 --stop 0.5 --xf 0.01 \
  --trace wecc-trace.csv --report wecc-report.json
```

## Case and reference

The base is CURENT's modified WECC case as distributed with ANDES, PTI 32, 100 MVA, 60 Hz. It has 179 buses, 203 branches, 60 fixed transformers, 104 loads, 40 fixed shunts and 29 GENCLS machines. The test pins the original SHA-256 values.

| File | SHA-256 |
| --- | --- |
| wecc.raw | `623ba186fc317abd3e61be456129bebfe8b1512819307e91b659ea7a299baad3` |
| wecc_gencls.dyr | `a95918c309bede7abdfe3779b7ecd82471dea13c28f1d5fb245dafb650d4d9e9` |

`tests/wecc_scale.py` builds temporary synthetic networks. For k copies, all replicas share unloaded PQ bus 2 (345 kV). Other bus IDs gain 1,000 times the zero-based replica index. Only the original bus 76 remains swing. Additional copies of 76 become PV at 5,174.76120985 MW as derived below. Each copy otherwise retains its equipment, load, dispatch, ratings, machine bases and H/D inputs. These are connected, highly symmetric systems of 178k + 1 buses with one common connection point. They do not represent an independently sourced large grid.

The test applies a bus 2 fault at 0.1 s, clears at 0.2 s and ends at 0.5 s. With R = 0 and X = 0.01/k pu, total fault admittance scales by k. For identical area solutions, the k contributions at the shared bus and the k-fold fault admittance cancel in the same balance equation as the original case.

`tests/wecc_reference.py` shares RAW tokenization and reads DYR parameters independently. It stamps the original admittance matrix, solves polar AC using SciPy HYBR, checks generator Q limits and requires AC mismatch and Norton equilibrium errors below 1e-8 pu. On system base each machine has X′ = ZX × 100/MBASE and internal voltage E = V + jX′ conjugate(S/V). Loads become fixed admittances. The reference eliminates network voltages separately for the intact and faulted topologies and integrates the classical swing equations with DOP853 (relative 1e-11, absolute 1e-13). This cross-check covers the classical equations. No vendor result was available.

The comparison covers every returned bus phasor, rotor angle and speed at every sample, using pre-switch voltages at the switching instants. The absolute tolerances are 2e-5 pu for initial complex voltage, 1e-3 pu for transient complex voltage, 2e-3 electrical rad for rotor angle and 2e-5 pu for speed. They are regression thresholds for this short experiment.

## Measurements on December 20, 2026

Local MacBookPro18,1, Apple M1 Pro (10 CPU cores), 16 GiB, Darwin 27.2.0 arm64. Python 3.12.11, ANDES 2.0.0, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1. Repository base `b51a0ec51528ca559a75e6eba5a5cbe6c1f8dadf` with local dynamics changes. Tested adapter SHA-256 `944e55f6f81980db3440aa009fc2c1664653219b120c109fd512d3454146adba`.

All stages ran serially with the thread settings above. The table shows one measured pass after imports and cache checks. Adapter time includes input checks, loading, setup, AC, initialization, integration and creation of the in-memory report and frame. It excludes synthetic case generation, disk export, UI and the separate reference calculation. RSS is the cumulative process high-water mark from `getrusage`, including prior tests and imports. It cannot isolate incremental case memory. The host had other active work, memory pressure and roughly 32–43 GiB of swap in use. Treat timing as observations on a shared host.

| Buses | GENCLS | Circuits | Adapter (s) | Reference and comparison (s) | Peak RSS so far (MiB) | Max initial error (pu) | Max phasor error (pu) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 179 | 29 | 263 | 0.554 | 0.194 | 193.0 | 9.560e-6 | 1.16404e-4 |
| 357 | 58 | 526 | 0.522 | 0.128 | 193.0 | 9.559e-6 | 1.16402e-4 |
| 713 | 116 | 1,052 | 0.693 | 0.115 | 196.9 | 9.557e-6 | 1.16397e-4 |
| 1,425 | 232 | 2,104 | 1.282 | 0.131 | 219.1 | 9.554e-6 | 1.16388e-4 |
| 2,137 | 348 | 3,156 | 2.726 | 0.198 | 227.3 | 9.550e-6 | 1.16379e-4 |

All five runs passed AC, initialization, trajectory and comparison checks. Each saved 66 samples, with maximum spacing 0.00833334 s rounded up. Worst rotor angle error was 1.276e-4 rad and speed error 2.900e-6 pu rounded up. Bus 2 dropped to 0.372781 pu and ended at 0.978033 pu across the ladder. ANDES warned that GENCLS field voltage was below its typical lower value of 1 at four machines per copy (original buses 5, 14, 39 and 102, approximately 0.943, 0.987, 0.996 and 0.954 pu). No field voltage was corrected to remove that warning. The sources of the largest synthetic run were RAW `e62ba51ae5d73ebc36d96057e90eab992407fcd6b8a7c27bb6cdaec12be5193b` and DYR `797b65c8b713be88ef2358ba1b60c351a7c24186474ca2b0e86c96b9a355f115`.

The 179-bus pair also ran with only the stop time extended to 12 s. The adapter took 2.455 s, the reference check 0.260 s and cumulative RSS reached 227.4 MiB. Its 1,446 samples spanned the recovery window at 150 buses above 100 kV. Worst errors were 3.879e-4 pu in complex voltage, 4.577e-4 rad in rotor angle and 8.993e-6 pu in speed. To repeat the comparison, call `run_pair` with the same settings as `check_stage` and `stop_s=12`, then pass the original bytes, one copy, report and frame to `tests.check_wecc_dynamics.compare`.

The CLI entry point was also exercised in the warm interpreter for 179 buses and 0.5 s. Its 523,311-byte CSV passed checksum and inventory validation and the same reference checks after parsing. The default three-bus study (bus 330, 1.0–1.1 s, X = 0.0001 pu, stop 12 s) reproduced all 1,447 rows and 11 columns of the packaged recording exactly after CSV parsing. The following 15 tests passed in the installed environment, including a forced history reset, an early fault, voltage-only output and the original WECC comparison.

```sh
"$PY" -B -m unittest -v GNN.tests.test_aeg_dynamic_inputs GNN.tests.test_dynamic_benchmark GNN.tests.test_raw_interchange
```

### Failures and corrections

* An initial run used the RAW value 5,174.765 MW for each extra PV copy. The 1,425-bus case exceeded the initial phasor limit (2.79737e-5 pu versus 2e-5). The original swing balances losses, so its specified RAW value does not guarantee identical area solutions.
* The independent AC solution gave 5,174.725463 MW for the swing. ANDES produced 5,174.761207 MW. Installed ANDES 2.0.0 `models/line/line.py` defines `yhk` with 1e-8 pu added to both series R and X. A second independent AC solve with that perturbation yielded 5,174.76120985 MW and agreed with ANDES phasors within 1.64e-9 pu. Only the additional synthetic PV dispatch uses this value. The reference checks it within 1e-6 MW, then uses the original unperturbed RAW impedances for all trajectory comparisons. All stages were repeated without changing tolerances.
* Some installed files were marked offloaded by macOS. A pre-change guard check was stopped during imports after 476 s. A fresh interpreter took 315 s just to import ANDES. The DYR mapping initially read empty and failed parsing. The installed file subsequently read in full (30,268 bytes) and the tests were rerun. These observations make cold interactive timings unreliable.
* In this installation, repeating the six default ZIP fractions in the options changed the order of PQ configuration keys used by the ANDES equation cache. The first integration test blocked an attempted parallel regeneration. Using the RAW solver's configuration order and verifying the effective fractions retained the same equations and avoided regeneration. A test-only guard raised on any attempt to regenerate code. It saw no calls after the fix. The solver, residuals and time integration ran normally.

### Limits and next validation

The synthetic cases exercise large inventories and repeated states with a symmetric disturbance. They provide little evidence about sparse factorization on a different topology, asymmetric disturbances, controller interactions, long-horizon memory or large modal solves. No independently sourced multi-thousand-bus matched dynamic case with a trusted vendor trajectory was available. No live server or browser performance was measured.

Before raising the interactive cap, compare a genuinely meshed large case with a matched independent trace, check shorter integration steps and longer horizons, measure fresh-process memory and cold start under controlled load, and benchmark UI delivery separately. For long studies, retain only requested channels or stream validated batches with explicit recovery coverage. Qualify eigenanalysis separately against the actual state count.
