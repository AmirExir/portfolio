# Public dynamic stability benchmark

For matched PTI RAW/DYR inputs, see [AEG Lab dynamics scaling and offline checks](DYNAMICS_SCALING.md).

The public ANDES Kundur two-area model ran a 12-second positive-sequence transient simulation and an independent small-signal analysis of the initial equilibrium. It has ten buses, four round-rotor synchronous machines, four governors and four exciters. Results below come from the simulator. Training a dynamic GNN would require many labeled disturbances, independent study families, and held-out events.

## Event and criteria

The experiment reproduces the temporary three-phase fault from the ANDES tutorial at academic bus 5. It starts at 1.0 s and clears at 1.1 s with the original intact network restored. The original case's timed line trip is disabled. The experiment uses the installed ANDES 2.0.0 Fault model's default impedance explicitly (resistance 0, reactance 0.0001 pu on the system base). An initial trial using 0.000001 pu stopped at fault application and produced no accepted traces. The package's fault reactance default and the tutorial's parameter table differ. [ANDES time-domain example](https://docs.andes.app/en/v2.0.0/tutorials/04-time-domain.html)

ERCOT Planning Guide §4.1.1.5(1) applies to transmission-level buses above 100 kV. Its numerical recovery target is 0.90 pu within five seconds after clearing for P1 and ten seconds for P2 through P7. Section 4.1.1.6(1) specifies at least 3% damping for power oscillations from 0.2 Hz to 2 Hz under P1 through P7. These sections are on printed page 4-7 of Section 4, revised October 29, in the December 1, 2026 compilation. The academic event has no assigned ERCOT or NERC category. Both windows serve as numerical references. [ERCOT Planning Guide, §§4.1.1.5–6](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=47)

Recovery uses the first recorded post-clearing sample at or above the threshold. A second diagnostic gives the first sample after the last below-threshold value through the final 12.0 s sample. This additional sustained-return measure is an engineering diagnostic. At the exact switching instant ANDES records the pre-switch solution, so the analysis starts with the next sample. No interpolation estimates an earlier crossing.

## Observed results on December 5, 2026

The 1/240-second run saved 2,888 samples. All six 230 kV buses reached the threshold within both reference windows and stayed above it for the remaining record. Four 20 kV generator terminals were outside the voltage criterion's scope.

| Academic bus | Lowest sampled voltage after clearing (pu) | First return, time after clearing (s) |
| --- | ---: | ---: |
| 5 | 0.72513 | 0.29177 |
| 6 | 0.76071 | 0.37510 |
| 7 | 0.76012 | 0.45843 |
| 8 | 0.87408 | 0.04593 |
| 9 | 0.90432 | 0.00010 |
| 10 | 0.93449 | 0.00010 |

Buses 9 and 10 were already above 0.90 pu at the first post-clearing sample. The independent 1/120-second run saved 1,449 samples and produced the same six within-window outcomes. Halving the step changed the largest sampled first-return time from 0.45802 to 0.45843 s. Across buses, the largest change in an individual first-return time was 0.00375 s. Both runs used implicit trapezoidal integration with a nonlinear convergence tolerance of 0.000001.

The initial-equilibrium linearization produced 52 eigenvalues. With a real-part tolerance of ±0.000001 per second, 51 had negative real parts and one was a reference zero. The original ANDES 2.0.0 aggregate counted the near-zero pole in its negative total as well. AEGLab recomputes mutually exclusive counts from the raw eigenvalues. Three conjugate pairs fell in the reference frequency band. For each positive-imaginary member, the damped frequency equals the imaginary part divided by 2π and damping ratio equals the negative real part divided by pole magnitude.

| Damped frequency (Hz) | Damping (%) |
| ---: | ---: |
| 0.64690 | 3.43092 |
| 1.10779 | 8.65530 |
| 1.14140 | 8.85528 |

This modal check concerns the intact equilibrium. Project-specific dynamic validation also needs credible event definitions and clearing actions, participation or power-channel evidence linking modes to the studied event, validated equipment and controls, and the applicable engineering review. PSCAD EMT waveforms, inverter switching behavior, and unbalanced or protection response remain outside this positive-sequence benchmark. [ANDES eigenvalue analysis](https://docs.andes.app/en/stable/tutorials/07-eigenvalue-analysis.html)

## Reproduce

Use a separate Python 3.12 environment. ANDES generates numerical model code on first use. Its normal cache location is the user's ANDES directory. Use a trusted installation and generated-code cache.

```sh
python3.12 -m venv /tmp/gnn-dynamics
/tmp/gnn-dynamics/bin/python -m pip install -r GNN/requirements-dynamics.txt
/tmp/gnn-dynamics/bin/python -m GNN.dynamic_benchmark \
  --report /tmp/kundur-120.json --trace /tmp/kundur-120.csv
/tmp/gnn-dynamics/bin/python -m GNN.dynamic_benchmark --step-s 0.004166666666666667 \
  --report /tmp/kundur-240.json --trace /tmp/kundur-240.csv
/tmp/gnn-dynamics/bin/python -m unittest GNN.tests.test_dynamic_benchmark -v
```

Reports contain the source case and script hashes, solver and numerical package versions, case inventory, event definition, criteria source, time-step settings, sampled results and trace checksum. The optional trace CSV contains time in seconds and all bus voltage magnitudes in pu. The source workbook used for these runs has SHA-256 `f725e03ba12d8207616f68acdd606bbd35e7c4a68f13e66d7db43925adac2ed8`.
