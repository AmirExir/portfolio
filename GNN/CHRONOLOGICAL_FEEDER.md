# A year of hourly load and solar on the 320-bus feeder

This qualification replays each available hour of 2019 UTC on the public Oberrhein distribution model in pandapower 3.2.1. Both voltage and thermal checkpoints were frozen before the replay. The inputs are hourly German national demand and solar profiles. The engineering references are balanced AC solutions on the generic feeder. [Oberrhein case](https://pandapower.readthedocs.io/en/v3.2.1/networks/mv_oberrhein.html) · [Open Power System Data release](https://doi.org/10.25832/time_series/2020-10-06)

## Dispatch and reference

The 2020-10-06 OPSD hourly release reports demand, solar output and installed capacity in MW. Each of the 147 source loads retains its share of the source MW and Mvar and its 0.98 power factor. Its multiplier is that hour’s `DE_load_actual_entsoe_transparency` divided by the 2018 German peak of 76,925 MW. All 153 source static generators carry technology type `PV` and have unity power factor. Their multiplier is contemporaneous `DE_solar_generation_actual / DE_solar_capacity`. The public case contains no wind generators. The unscaled totals are 61.86 MW and 12.56 Mvar of load and 22.07 MW of PV. The source topology, switched equipment, transformer taps, voltage setpoints and continuous equipment ratings are fixed.

Hours with missing input remain in the report with their timestamps and field names. Zero solar is a valid input and scaling factors are unclipped. Bus voltage violations use strict limits of 0.95 and 1.05 pu. A branch violates its continuous rating above 100% of rated current, verified at both terminals. The point screen, its previously calibrated review band and the uncorrected radial approximation all see the same dispatch. Review-band results count intervals extending outside a voltage limit or above a continuous rating. For a supplied dispatch, the operational feeder CLI also requests AC review because the original calibration population was independently randomized. [Engineering definitions and calibration](AC_BENCHMARK.md)

## 2019 results

The 2019 run accepted all 8,735 complete hours. Published capacity was missing for the last 25 hours, starting at 23:00 UTC on December 30. Each accepted hour contributed 320 bus voltages and 318 branch loadings. Point errors are mean absolute errors. Counts are equipment-hours.

| Target and screen | Correct alerts | False alerts | Misses | Recall | Point error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Voltage, radial approximation | 351,806 | 0 | 401,231 | 46.72% | 0.009599 pu |
| Voltage, frozen GNN point | 738,313 | 23,315 | 14,724 | 98.04% | 0.001291 pu |
| Voltage, GNN review band | 753,037 | 299,572 | 0 | 100% | — |
| Thermal, radial approximation | 5,154 | 0 | 89,463 | 5.45% | 2.7030 percentage points |
| Thermal, frozen GNN point | 91,945 | 1,895 | 2,672 | 97.18% | 0.1431 percentage points |
| Thermal, GNN review band | 94,617 | 31,599 | 0 | 100% | — |

Load factors ranged from 0.43282 to 0.99202 and solar factors from 0 to 0.61044. All hours were within the original random generator's configured system-factor ranges. In 4,414 hours the solar factor fell below 0.003998, the smallest value among the realized training scenarios. Across those hours the point screen missed 5,473 voltage violations and raised 9,649 false alerts. It missed 1,053 thermal violations and raised 829 false alerts. Across the other 4,321 hours, it missed 9,251 voltage and 1,619 thermal violations, with 13,666 and 1,066 false alerts respectively. The synchronized spatial pattern is also a change from the training sampler, which varied devices independently around the global scale.

The single-threaded CPU run took 158.4 seconds, including 17.0 seconds for joint feature construction and inference and 133.9 seconds for AC and terminal-current checks. Review radii selected before replay were 0.009061 pu and 2.4876 percentage points. The monthly report sums reconcile to the annual totals. November alone contributed 762 of the 2,672 thermal misses. [Annual and monthly results](runs/reference/feeder/chronological-2019.json)

## Run locally

Install the repository GNN and optional AC requirements and use the frozen `mv_oberrhein-voltage.gmodel`, `mv_oberrhein-thermal.gmodel` and `mv_oberrhein-study.json` from the same training run. The comparison uses the 2020-10-06 hourly CSV with SHA-256 `6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8`. Run these commands from the repository root.

```sh
curl --fail --location --output /tmp/opsd-20201006-hourly.csv \
  https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m GNN.chronological_feeder \
  --profile-csv /tmp/opsd-20201006-hourly.csv \
  --checkpoints GNN/runs/reference/feeder \
  --output /tmp/oberrhein-2019.json
.venv/bin/python -m unittest GNN.tests.test_chronological_feeder -v
```

Use a new output filename. The JSON includes the checkpoint digests, source case and profile digests, training metadata digest, solver settings and package versions. Each target includes calendar-month, full-year and training-factor-range breakdowns. Months group complete UTC hourly snapshots, so the same physical asset can contribute an event in consecutive hours. German national shapes do not capture local geography, feeder telemetry, customer diversity or individual PV orientation. The experiment measures retrospective dispatch screening. Accuracy at a forecast horizon, emergency ratings, equipment outages, automatic controls and phase unbalance require separate evidence.
