# Unbalanced distribution voltages on the IEEE 13-node test feeder

An unbalanced feeder can have a different voltage magnitude on every energized phase of the same bus. This experiment compares phase-level model estimates with a 60 Hz unbalanced power-flow solution. Each output is a phase-to-neutral voltage magnitude in per unit. A single balanced positive-sequence magnitude per bus would discard the phase differences in the training target. [IEEE PES distribution test feeders](https://cmte.ieee.org/pes-testfeeders/wp-content/uploads/sites/167/2017/08/testfeeders.pdf)

## Case and equipment

The public OpenDSS case conventionally called the 13-node feeder contains 16 named simulator buses, including `sourcebus`, the intermediate regulator bus `rg60`, and the intermediate load bus `670`. The compiled circuit contains **41 energized bus-phase nodes**. For example, 611 has only phase 3, 652 only phase 1, and 645 phases 2 and 3. The feeder model includes line impedances with mutual coupling, delta and wye loads, unequal single-phase demands, and a three-phase and a single-phase capacitor. The source declares voltage bases of 115 kV, 4.16 kV and 0.48 kV. [Public OpenDSS feeder listing](https://sourceforge.net/p/electricdss/code/HEAD/tree/trunk/Distrib/IEEETestCases/13Bus/)

| Source inventory | Count |
| --- | ---: |
| Bus-phase nodes | 41 |
| Line elements, including the closed switch | 12 |
| Transformer elements, including regulators | 5 |
| Single-phase regulator controls | 3 |
| Capacitor elements | 2 |
| Load elements | 15 |

An independent solve of the pinned original circuit on DSS-Python 0.15.7 (DSS C-API 0.14.5) converged. The source regulators settled at tap positions 9, 6, and 9 on phases 1, 2, and 3. Bus 611 phase 3 was at 0.96083 pu, while bus 675 phase 2 was at 1.04264 pu. The integration test compares the generated nominal reference against these two measurements, checks physical phase membership and reruns seeded operating points.

The source deliberately models a very low impedance substation transformer to approximate the published benchmark's feeder-head conditions. Treating the model as a replica of a particular utility feeder would require measured phase connections, parameters, controls and independent study results. The 0.95–1.05 pu band is an experimental distribution screening band. Its class labels carry no ERCOT transmission compliance interpretation.


## Inputs and operating points

Each scenario starts by recompiling the nominal circuit. All 15 scheduled demands receive a shared uniform multiplier from 0.55 through 1.35 and a per-load uniform multiplier from 0.75 through 1.25. Each load's kW and kvar change together. Regulators act in the solver for every operating point. Unconverged power flow or unfinished control actions stop the study.

The graph retains the nonzero off-diagonal admittance pattern of the nominal case, including cross-phase connections. Node inputs include the phase indicator, line-neutral voltage base, the fixed nominal solved reference, capacitor share, local scheduled wye and delta load shares, and the aggregate scheduled shares for that phase. A delta schedule is distributed across its connected terminals as an input representation. These scheduled shares do not represent measured phase injections. Scenario-specific solved voltages and final regulator taps are withheld from the predictors. Every topology in this experiment descends from the same circuit.

Two runs using the same seed and six operating indices reproduce the voltage targets, features and topology in the integration test. The nominal reference stays constant across operating points. A separate control check applies uniform load multipliers of 0.8, 1.0 and 1.2, restoring the original case each time. Regulator tap steps changed from (9, 6, 9) at nominal load to (11, 8, 11) at 1.2 times nominal. At 1.2 times nominal the phase 3 voltage range was 0.94634–1.06846 pu. These are power-flow observations on this public circuit.

The feeder code verifies all three source files against fixed hashes before passing a copy to the simulator. The source revision and equipment data can be inspected directly. [Pinned DSS-Extensions public feeder](https://github.com/dss-extensions/electricdss-tst/tree/2f65ebd3ea21546102fc96345fc0cee7bcf33537/Version8/Distrib/IEEETestCases/13Bus)

## Measured voltage prediction

All 240 sampled operating points converged. Training used 144 complete scenarios. A further 24 selected the checkpoint, 24 calibrated the review radius, and 48 supplied the held-out test. The 1,968 test bus-phase observations contained 60 low and 118 high voltages.

| Estimate | Voltage MAE (pu) | True positives | False negatives | False positives |
| --- | ---: | ---: | ---: | ---: |
| Fixed nominal solution | 0.00868 | 64 | 114 | 32 |
| Phase GNN point estimate | 0.00218 | 155 | 23 | 25 |
| Ridge with all scheduled loads | 0.00192 | 167 | 11 | 12 |

The GNN detected 87.1% of the out-of-band observations, compared with 36.0% for the nominal snapshot and 93.8% for ridge. Expanding the GNN screen using its independently calibrated 0.01033 pu radius flagged all 178 violations but also flagged 252 normal observations. Out of 48 held-out operating points, 44 had every node's absolute error inside that radius. The ridge comparison was the strongest point predictor on this fixed feeder. Testing a different topology or control strategy would require independent evidence. [Local reference report](runs/reference/phase/ieee13.json)

This phase model predicts voltage. The checked line records and line codes do not declare explicit normal and emergency conductor ampacities. A separate phase-current training target would require traceable rating data and a declared thermal criterion.

## Reproduce

Install the application dependencies and the optional DSS-Python dependency. The first command below fetches only the three hash-pinned files into an empty directory or reuses the matching files there. For an offline run, prepopulate that directory with the verified files and omit `--fetch`.

```sh
.venv/bin/python -m pip install -r GNN/requirements-dss.txt
OMP_NUM_THREADS=1 .venv/bin/python -m GNN.phase_feeder \
  --source-dir /tmp/ieee13-public-case --fetch --scenarios 240 --seed 6817 \
  --fit-seed 391 --epochs 60 --output /tmp/ieee13-voltage-evaluation.json
GNN_IEEE13_SOURCE_DIR=/tmp/ieee13-public-case OMP_NUM_THREADS=1 \
  .venv/bin/python -m unittest GNN.tests.test_phase_feeder -v
```

The output includes model and dependency versions, source hashes, source load order, sampling rules, scenario and group IDs by split, checkpoint selection history, regulator sensitivity, per-phase errors and violation counts. The nominal comparison reuses the original source snapshot. The ridge comparison uses all 15 device-level P/Q schedules to estimate all phase voltages. The graph model learns a voltage correction from phase-resolved local and feeder-wide inputs. Its separate calibration split supplies an uncertainty radius used to flag additional rows for review.
