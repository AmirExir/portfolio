# Intact ACTIVSg2000 thermal screening

The original classification experiment and its checkpoints are documented below. A subsequent paired study regenerated signed terminal MW/Mvar for these same dispatches and trained continuous residual models. It compares branch-wise linear regression, GraphSAGE, the DC approximation and this classifier at frozen operating thresholds. [Transmission residual regression benchmark](ACTIVS_RESIDUAL.md)

This experiment asks whether independent synthetic load and dispatch changes can overload a branch in the public 2,000-bus case while all online generators remain within their published steady-state MW and Mvar bounds. It examines all 3,206 branches, including all 847 cross-voltage impedance elements. The topology, source bus IDs, commitment, generator voltage setpoints and equipment ratings stay fixed. The case contains continuous rate A in MVA and zero rate B/C throughout. The study covers intact operation with finite positive voltage magnitude at every bus. [Pinned MATPOWER 8.1 case](https://github.com/MATPOWER/matpower/blob/8.1/data/case_ACTIVSg2000.m)

## Scenario and acceptance rules

- Each operating point gets an independent NumPy generator from `SeedSequence([seed, index])`. Total load varies uniformly between 90% and 112% of the source. Apply a common multiplier sampled uniformly from 0.85–1.15 within each of 28 source zones and independent site multipliers from 0.95–1.05. Normalize the combined relative factors to the sampled total. Each site's original MW and Mvar change in the same proportion.
- Start from each committed unit's source MW. Independently draw a zonal offset from −0.25 to +0.25 and a unit offset from −0.20 to +0.20. Multiply their sum by the unit's feasible MW range, add it to its initial output and cap the result at the source limits. A fixed-output unit stays fixed.
- Set the initial aggregate MW target using the published ratio of total generation to demand. Redistribute the difference using the original positive MATPOWER area participation factors for all 432 online units. This experiment applies those factors throughout the system. Units reaching their limits leave the remaining allocation. The published reactive capability-curve and ramp fields are zero, so the modeled envelope is the specified P/Q rectangle at each snapshot. Commitment, time-linked ramping, reserve procurement and economic dispatch would require additional study.
- Solve nonlinear AC power flow with pandapower 3.2.1 using the shared Newton–Raphson solver settings and generator Q limits. Use one angle reference. After each AC solve, redistribute the reference unit's real-power mismatch across participating units by the same bounded allocation and solve again. Accept a residual reference adjustment of at most 0.005 MW within eight rounds. This is explicit distributed MW balancing through repeated solves.
- Require all 2,000 bus voltage magnitudes positive and finite, all 432 in-service unit results within source P/Q limits to 0.000001 MW/Mvar, every branch-terminal P/Q finite, and the maximum absolute nodal mismatch in either MW or Mvar at most 0.00001. Nodal balance sums all units, loads, shunts and both terminals of each branch.
- A thermal positive means the larger terminal apparent power exceeds its matched source rate A by more than 0.00000001 percentage point. Separately count accepted cases whose 1,551 buses above 100 kV all lie within the intact 0.95–1.05 p.u. benchmark band. Both observations use this fictitious case. An accepted generator/balance solution can have a voltage violation. [Engineering criteria and applicability](ERCOT_CRITERIA.md)
- Evaluate the published generator-specific quadratic costs in MW on each accepted dispatch, without changing the sampled schedules based on cost. Cost is contextual and uses source model cost units per hour. All predictions and feasibility findings are conditional on this sampling design and the accepted AC solutions.

## Discovery

Seed 20261206 produced 58 accepted operating points from 96 draws. The other 38 failed AC convergence. Six independent accepted operating points exceeded a source rating, yielding nine positive branch observations among 185,948, with a maximum of 109.73%. No accepted operating point kept every monitored voltage inside the intact band. Between 304 and 315 online units changed MW from their initial schedule as part of balancing. The accepted quadratic costs spanned 1.14–1.39 million source cost units per hour and the published dispatch cost was 1.26 million. The canonical discovery replay took 106 seconds locally and its outcomes were excluded from model fitting and evaluation.

## Reproduction

Install the project and optional AC requirements, then obtain the published case as described in the [2,000-bus case guide](ERCOT_CRITERIA.md#texas-footprint-synthetic-2000-bus-scale-test). Run from the repository root. The case SHA-256 is `8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b`.

```sh
python -m GNN.activs_thermal_probe --case-file /tmp/case_ACTIVSg2000-8.1.m \
  --seed 20261206 --groups 96 --output /tmp/activs-discovery.json
python -m GNN.activs_thermal_probe --case-file /tmp/case_ACTIVSg2000-8.1.m \
  --seed 731205 --groups 600 --output /tmp/activs-confirm.json
python -m GNN.activs_thermal_learning --case-file /tmp/case_ACTIVSg2000-8.1.m \
  --shards /tmp/activs-confirm.json --epochs 30 --threads 4 \
  --output /tmp/activs-thermal-evaluation.json --checkpoint /tmp/activs-thermal.gmodel
```

For parallel AC solves use four independent `--groups 150` runs with `--start-index` values 0, 150, 300 and 450 and separate output files. Pass all four files to `--shards`. Records carry their original operating point index. The evaluator rejects duplicate or missing indices and inconsistent seeds/source versions.

The fixed candidate uses residual GraphSAGE on the branch adjacency graph with the two endpoint feature sets, source rate A and branch type, the solved intact base loading, and an incremental DC estimate. Features are rebuilt from seed and initial schedules. Scenario-end AC flow, balancing and voltage results supply targets and validation checks only. The fitted normalizer uses training groups. Complete operating points are assigned to train/validation/test at approximately 60/20/20 using seed 731205. Fit 30 epochs, retaining the minimum validation weighted cross-entropy checkpoint. The GNN alert cutoff maximizes validation precision subject to at least 90% validation recall, with ties favoring recall then higher cutoff. Compare the fixed physics estimate at 100%, its validation-adjusted cutoff, same-branch training-majority alerts and same-branch training frequency at a validation-adjusted cutoff.

## Independent 600-point confirmation

Of 600 prespecified fresh operating points, 365 passed AC convergence, unit capability and nodal checks. The other 235 failed AC convergence. Of the 365 accepted, 29 had at least one thermal overload. Across 1,170,190 monitored branch observations there were 66 overloads on 26 distinct branches, with a peak of 120.59% of rate A. Five accepted cases also kept every monitored voltage in band. None of those five exceeded a thermal rating in 16,030 branch observations. The sample establishes intact-grid overloads under the generator capability and balance checks. Evidence for overload prediction with all monitored voltages simultaneously in band is still absent.

| Partition | Operating points | Branch observations | Overloads | Points with an overload | Distinct overloaded branches |
|---|---:|---:|---:|---:|---:|
| Training | 219 | 702,114 | 35 | 16 | 22 |
| Validation | 73 | 234,038 | 19 | 6 | 13 |
| Test | 73 | 234,038 | 12 | 7 | 9 |

The fixed GNN selected epoch 8 out of 30. Its validation alarm cutoff was 0.977327; the DC approximation's validation cutoff was 97.961385% of rate A. Twelve AC-positive branch observations across seven held-out operating groups give limited precision on recall. Repeated observations on the same branch and within an operating point are dependent.

| Held-out method | TP | FP | FN | Precision | Recall | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Residual GraphSAGE, validation cutoff | 10 | 288 | 2 | 3.36% | 83.33% | 0.587 |
| Residual GraphSAGE, default argmax | 12 | 2,873 | 0 | 0.42% | 100% | 0.587 |
| Base AC + DC change, physical 100% cutoff | 7 | 0 | 5 | 100% | 58.33% | 0.946 |
| Base AC + DC change, validation cutoff | 9 | 2 | 3 | 81.82% | 75% | 0.946 |
| Same-branch training majority | 0 | 0 | 12 | — | 0% | 0.014* |
| Same-branch training frequency, validation cutoff | 9 | 1,597 | 3 | 0.56% | 75% | 0.014 |

*Average precision uses the continuous underlying score for each method. The training-majority alert rule issued no alerts. The unit of the table is a branch observation. At the group level the validation-cutoff GNN detected at least one correct branch in every one of the seven groups with overloads and issued false alarms in 38/66 groups without overloads. The validation-cutoff DC method detected six of seven positive groups and issued alerts in two of 66 negative groups. It offered a lower false-alarm workload in this study. Exact AC power flow remains necessary to adjudicate alerts and investigate unresolved cases.

In this workspace the [discovery report](runs/reference/ieee/thermal/activsg2000-thermal-discovery.json), [complete confirmation inputs and AC labels](runs/reference/ieee/thermal/activsg2000-thermal-confirmation.json), [comparison report](runs/reference/ieee/thermal/activsg2000-thermal-evaluation.json) and [numeric GNN checkpoint](runs/reference/ieee/thermal/activsg2000-thermal.gmodel) are local generated artifacts. The checkpoint includes its selection threshold, source case identity and feature-code fingerprints. The four parallel AC shards each took roughly three minutes on this Mac. Model feature replay, fitting and evaluation took 64 seconds on CPU using four Torch threads. The confirmation generator fingerprint precedes an output-file protection change. Its sampling, power-flow and screening logic are identical to the retained generator.

## Score a new intact operating point

The predictor accepts the exact source case and a new scenario seed/index. It solves the fixed source base once, reconstructs the proposed initial schedules and produces 3,206 predictions before any AC solve of the proposed operating point. The CSV carries the 1-based source MATPOWER branch row, both original bus IDs, rated MVA, base loading, DC estimated loading in percent, the physical and validation-based DC alarms, the uncalibrated GNN score, its validation alarm, and the case and model digests. Parallel source branches retain separate rows. These predictions apply to the generator and topology specified above.

```sh
python -m GNN.predict_activs_thermal \
  --model GNN/runs/reference/ieee/thermal/activsg2000-thermal.gmodel \
  --source-case GNN/runs/reference/ieee/case_ACTIVSg2000.m \
  --seed 890123 --index 0 --output /tmp/activs-new-thermal.csv
```

Add `--verify-ac` with a new output filename to record the independent nonlinear AC result. A rejected or nonconverged solve retains its status and leaves the verified result columns empty. The fresh example and an archived held-out operating point were scored with the deployed checkpoint. The fixed training replay reproduced all 30 epoch losses, every learned parameter byte, both validation cutoffs and the 73-group held-out metrics. The canonical checkpoint SHA-256 is `23cf2fb01f3ae1ff5fed9ec4d6ab683bbf4ae3ca17d2d479d045a07e5e392032`.

For seed 890123, index 0 returned seven GNN alerts and zero DC alerts. That case did not converge during AC verification, so every verified value was empty. The proposed-schedule predictions were identical with and without the verification switch. Index 1 passed AC verification across all 3,206 branches, with a peak of 92.90% of rate A, six GNN alerts and zero DC alerts. On the archived seed 731205, index 152, AC reproduced the original overload at 100.078% of rate A. The GNN identified that overload among 11 alerts. Both DC thresholds gave zero alerts in that operating point.
