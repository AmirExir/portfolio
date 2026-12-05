# ERCOT transmission criteria and the IEEE benchmark

Reviewed December 5, 2026. ERCOT lists the combined Planning Guide effective December 1, 2026. Its Section 4 carries the October 29, 2026 revision. The combined Nodal Protocols and their Section 2 rating definitions are effective December 1, 2026. The local official-document collection contains an older Section 4 dated December 15, 2025 and a July 2026 Protocols Section 2. The references below use the effective ERCOT publications. [Planning Guide library](https://www.ercot.com/mktrules/guides/planning/library) · [Section revision dates](https://www.ercot.com/mktrules/guides/planning/current) · [Nodal Protocol library](https://www.ercot.com/mktrules/nprotocols/library)

## Governing requirements and study evidence

| Topic | Effective provision | Evidence a study would need |
| --- | --- | --- |
| Absolute voltage | Planning Guide §4.1.1.4(1)(a–b), p. 4-6. At transmission buses **above 100 kV**, the P0 band is 0.95–1.05 pu, and the P1–P7 post-contingency band is 0.90–1.05 pu. §4.1.1.4(2) accepts different limits under the specified TSP notification conditions. [Guide, pp. 4-6–4-7](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=46) | Nominal kV, event definition, applicable TSP limits and solved voltage on the same base. The IEEE study borrows these bands and treats their endpoints as in range. |
| Voltage deviation | §4.1.1.4(1)(c), p. 4-6. A change exceeding 8% requires further analysis to assess voltage stability at eligible load-serving buses above 100 kV after a P1–P7 event. The paragraph excludes buses on radial systems serving only Resource Entities and/or Load. [Guide, p. 4-6](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=46) | Matched pre/post voltages, bus service and radial classifications, any TSP-specific criteria, and follow-up analysis. An absolute voltage class alone cannot determine this outcome. |
| Thermal | NERC TPL-001-5.1 Table 1, notes (e–f), requires compliance with the applicable Facility Rating and ties permissible adjustment time to rating duration. ERCOT adds event-specific performance requirements in §4.1.1.2 and Table 1, pp. 4-3–4-5. Protocols §2, “Rating,” p. 2-78 defines continuous normal and two-hour emergency MVA ratings, accounting for ambient temperature and series terminal equipment. The 15-minute rating has separate qualifications. [NERC Table 1](https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf#page=21) · [ERCOT events](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=43) · [Ratings definitions](https://www.ercot.com/files/docs/2026/11/27/December-1-2026-Nodal-Protocols.pdf#page=158) | Facility owner, limiting equipment, applicable rating, temperature, direction where relevant, time horizon, both-terminal MVA, and allowed corrective actions. Missing emergency ratings prevent emergency thermal decisions. |
| Post-transient voltage stability margin | §4.1.1.3(1), p. 4-6. Study a defined area's peak load increased by 5% for P0/P1 or 2.5% for P2–P7, supplied from outside the area. [Guide, p. 4-6](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=46) | Area definition, expected peak, external supply, transfer pattern, generator reactive limits and post-transient controls. Uniformly sampling system load does not test this margin. |
| Transient voltage recovery | §4.1.1.5(1), p. 4-7. Buses above 100 kV must recover to 0.90 pu within 5 seconds of fault clearing for P1 or 10 seconds for P2–P7. [Guide, p. 4-7](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=47) | Validated dynamic base, fault and clearing time, protection and controls, and voltage trajectories long enough to assess recovery. |
| Damping | §4.1.1.6(1), p. 4-7. P1–P7 oscillations from 0.2 to 2 Hz require a damping ratio of at least 3%. [Guide, p. 4-7](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=47) | Dynamic model and event responses or validated modal analysis, with identified frequencies and damping. A converged AC solution supplies neither. |

ERCOT's additional prescribed events include common-tower outages, DC tie and large-load events, and selected successive outages with intervening system adjustments. NERC Table 1 distinguishes P0, intact, from P1–P7 event classes and specifies protection assumptions. Opening a sampled line tests one post-opening topology. It does not simulate a fault sequence or demonstrate performance across those classes. NERC lists TPL-001-5.1 as enforceable and TPL-001-6 as pending regulatory approval at this review date. [ERCOT §4.1.1.2](https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=43) · [NERC Table 1](https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf#page=22) · [NERC standard status](https://www.nerc.com/standards/reliability-standards/tpl)

## What the software measures

The IEEE study runs balanced Newton–Raphson AC power flows in pandapower at independent sampled operating points. Each sampled point has an intact case and a single line opening. Their common operating point stays together when splitting training, validation and test scenarios. Every modeled bus participates in the power flow and graph. Only buses with nominal voltage strictly greater than 100 kV contribute to the voltage training loss, baseline and score. A 1e-8 pu comparison tolerance handles solver roundoff at an exact limit. It is an implementation tolerance. The GNN voltage predictors include scheduled P/Q demand, scheduled generation, controlled-bus setpoints, topology, nominal kV and the scenario condition. The solver also uses branch impedances, shunts and transformer settings, which the IEEE voltage GNN receives only indirectly through differences among training observations. The IEEE cases carry their own equipment models and represent generic test systems. The ERCOT benchmark comparison treats an opening as the studied post-event condition and assumes no facility exceptions.

For RTS-24 intact cases, the test uses the larger terminal apparent power in MVA, against the source MATPOWER continuous rating (175/500 MVA lines and 400 MVA transformers). Exact equality passes, with 1e-8 percentage-point numerical tolerance. The study excludes post-opening thermal decisions because the import does not retain independently verified emergency ratings. The 118- and 300-bus imports carry placeholder thermal ratings and contribute only voltage results. The bundled historical dataset lacks the information needed for physical criteria. The Oberrhein distribution feeder study has its own stated demonstration limits. [MATPOWER RTS-24 branch data](https://github.com/MATPOWER/matpower/blob/master/data/case24_ieee_rts.m) · [IEEE runner](ieee_benchmark.py)

The JSON report includes source/code hashes, solver settings, per-scenario status, missed solutions, and class-conditional metrics. The AC comparison depends on the modeled dispatch, slack response, controls and solver convergence. Failed, islanded or otherwise incomplete solutions must remain visible in the study totals. The benchmark does not resolve the 8% investigation trigger, post-transient margin, frequency response, damping, voltage recovery or full ERCOT/NERC contingency coverage. These IEEE AC runs have no ERCOT system model, operating records, registered TSP limits or independently validated dynamic model linked to each scenario. The separate [dynamic benchmark](DYNAMICS.md) describes its own cases and scope.

For reproduction, SHA-256 of the official combined PDFs examined on the review date was `dd8c830246f6d28ef67fb8ce0ee919f2dd7372a11d4605764e44911e324fb64b` for the Planning Guide and `952c144309be6224c0c407ff496ec81762cb6361d1fe3395c270b27262cb2dd3` for the Nodal Protocols.

## Reproducing the IEEE comparisons

Install the main and AC benchmark requirements from the repository root. The commands below produce new JSON files and refuse to overwrite an existing study.

```sh
.venv/bin/python -m pip install -r GNN/requirements.txt -r GNN/requirements-ac.txt
for grid in case24_ieee_rts case118 case300
do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m GNN.ieee_benchmark \
    --case "$grid" --groups 60 --epochs 40 --seed 42 --report "/tmp/$grid-base42.json"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m GNN.ieee_benchmark \
  --case case24_ieee_rts --profile redispatch --groups 400 --epochs 40 --seed 202 \
  --report /tmp/rts24-redispatch202.json
```

The base profile samples a 0.70–1.20 load and dispatch scale with smaller site-level load variations. Source generator P bounds and PV generator Q limits are applied. The slack balances losses and mismatch and its feasibility is unverified in the base profile. Each condition is solved afresh with generator Q limits. On these runs, a minimum validation-loss checkpoint and architecture were selected between GCN and residual GraphSAGE. Scores condition on convergence and finite positive voltages at all buses.

| Base case | Accepted of 120 | Held-out voltage events caught / actual | False alarms | Voltage macro F1 | Bus-history macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTS-24 | 117 | 108/111 | 28 | 0.919 | 0.609 |
| IEEE 118 | 116 | 25/26 | 5 | 0.946 | 0.497 |
| IEEE 300 | 55 | 349/371 | 104 | 0.908 | 0.926 |

RTS-24 had one nonconvergence and two incomplete solutions. IEEE 118 had four incomplete solutions. IEEE 300 had 62 nonconvergences and three incomplete solutions, leaving 30 distinct operating groups for all splits and six in the test split. Only 221 of the 300 nodes exceed 100 kV. Convergence failures carry no labeled voltage outcome. They are a material limitation on real-world screening coverage.

No RTS-24 overload occurred among the 2,280 intact branch samples in the base study. A separate RTS-24 challenge used seed 202 and 400 new operating points. It scaled total demand by a uniform 0.90–1.12, redistributed it among sites while preserving local power factor, and randomized dispatch within unit limits. The schedule allowed 2.5% estimated losses before the AC solve. The challenge rejected solved slack P or Q outside the published capability, retaining 48 intact and 42 post-opening solutions of 800 attempts in total. The other outcomes comprised 683 slack-capability rejections, 17 nonconvergences and 10 incomplete solutions. The samples represent a synthetic stress distribution with limited acceptance.

Across the 48 eligible intact cases, 19 of 1,824 branch observations exceeded their continuous MVA ratings. Maximum utilization was 132.68%. In nine held-out intact cases the model identified all three overloads, issued six false alarms, and correctly classified 333 in-limit observations. That yields positive precision 0.333 and recall 1.000 on three positives. Additional independent overload cases would be needed to estimate a dependable miss rate. Neither operating profile assesses thermal performance under emergency ratings.

## Texas-footprint synthetic 2,000-bus scale test

ACTIVSg2000 is a fictitious network built by Texas A&M and collaborators. Its physical equipment, topology and operating points are synthetic. This case uses the August 2018 model in MATPOWER release 8.1. Birchfield, Xu, Gegner, Shetye and Overbye describe the network synthesis and validation. The source data carry a CC BY 4.0 license. [Texas A&M case description](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000/) · [MATPOWER 8.1 release data](https://github.com/MATPOWER/matpower/blob/8.1/data/case_ACTIVSg2000.m) · [IEEE paper, DOI 10.1109/TPWRS.2016.2616385](https://doi.org/10.1109/TPWRS.2016.2616385)

```sh
curl -fL https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case_ACTIVSg2000.m \
  -o /tmp/case_ACTIVSg2000-8.1.m
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m GNN.ieee_benchmark \
  --case activsg2000 --source-case /tmp/case_ACTIVSg2000-8.1.m \
  --groups 80 --epochs 40 --seed 917 --report /tmp/activsg2000-917.json
```

The loader requires SHA-256 `8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b`, reads literal numeric tables and converts them with pandapower at 60 Hz on the 100-MVA base. It preserves all 2,000 source bus IDs, nominal voltages, generator locations/status and both endpoints of every source branch. It includes all 2,359 converted lines and 847 cross-voltage, unit-ratio branches that pandapower represents as impedances. The source contains 544 generator records (432 online). The independent circuit check applies the published complex bus voltages to the converted branch admittance matrices and compares all 12,824 terminal P/Q components to the published flows. The largest discrepancy was 0.011 MW/Mvar across components, within the 0.02 MW/Mvar check for rounded source inputs. The new Q-limited intact AC power flow differed from the published voltage solution by up to 0.03066 pu. Benchmark labels refer to the newly solved operating points.

The synthetic scale test draws 80 operating groups from seed 917. Common demand multipliers are uniform on [0.90, 1.10] and independent local P/Q multipliers on [0.97, 1.03]. The commitment is fixed. Scheduled MW moves in proportion to unit headroom within the original P limits, using the source generation/demand ratio for losses and the original slack MW target. The AC solution determines final slack P/Q. The benchmark rejects unsupplied or nonconverged solutions and out-of-range actual slack P/Q. Each group has one intact case and one opening sampled uniformly among the 2,359 converted lines. The 847 impedance-modeled branches remain in every AC solution and graph, and are excluded from outage selection. For voltage, 1,551 buses above 100 kV contribute labels. Intact thermal flags compare the maximum terminal MVA with the original MATPOWER rateA at each of the 3,206 branches. The source normal ratings span 19–4,352 MVA. RateB and RateC are zero throughout, so this test contributes no emergency thermal labels. The original generator schedules, ratings and source case file remain available for reproduction.

The Mac run took 180.22 seconds wall-clock with one Torch CPU thread, including conversion, 160 AC attempts and both classification tasks. The timing environment did not supply peak memory. Of 160 attempts, 115 converged with complete voltages and acceptable slack P/Q (57 intact, 58 post-opening), and 45 did not converge. Voltage training/validation/test used 37/11/11 usable operating groups and 72/22/21 solved scenarios. On 32,571 monitored test observations, the residual GNN caught 1,169 of 1,270 voltage excursions, missed 101 and raised 6,281 false alarms. Its recall was 92.05% and precision was 15.69%. Macro F1 was 0.578, versus 0.515 for the fixed GCN and 0.610 for the same-bus historical mode. The historical mode detected 14.65% of the excursions. These outcomes quantify an important tradeoff in alert volume.

All 182,742 assessed intact branch observations lay within their normal ratings. The intact thermal train/validation/test split contained 35/11/11 independent groups. The 35,266 test branch observations contained zero overloads, so this run provides no positive-event thermal validation at 2,000 buses. All classifications and case timings are conditional on the stated synthetic operating distribution and solver/acceptance policy.

### Paired prior-voltage experiment

Run the prespecified comparison on a new set of operating groups with the pinned case file from the preceding command.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m GNN.ieee_benchmark \
  --case activsg2000 --source-case /tmp/case_ACTIVSg2000-8.1.m \
  --base-voltage-comparison --groups 80 --epochs 40 --seed 20261205 \
  --report /tmp/activsg2000-prior-voltage-20261205.json
```

One Q-limited AC solution of the original intact source schedule is available before generating any of these operating points. Its voltage magnitude is fixed for every new scenario. Changes in scheduled bus load P, load Q and generation P are computed against that intact base. The added inputs are these three schedule differences, the fixed reference magnitude, and the reference magnitude's margins to the applicable lower and upper voltage limits. The post-opening flag selects the post-event lower limit. Features contain no solved voltage, Q response, or branch flow from the newly sampled scenarios.

Both residual GraphSAGE models use the same accepted networks, grouped partitions, training configuration and 40-epoch budget. Per-class weighted validation cross-entropy selects each checkpoint. Two operating decisions are reported for both models. The first assigns the highest-scoring class. The second maximizes precision among validation cutoffs achieving at least 90% validation recall, breaking ties first toward higher recall, then the higher cutoff. The cutoff applies to uncalibrated class scores. Both checkpoints and cutoffs are fixed before scoring either test model. A deterministic comparator reuses the original intact voltage at each bus and applies the limits of the tested condition to that fixed voltage.

With seed 20261205, 135 of 160 attempts were accepted and 25 failed to converge. Grouped train/validation/test splits contained 43/13/13 operating families, comprising 84/26/25 solved cases. The 25 held-out cases had 481 excursions in 38,775 monitored bus observations. Each model selected epoch 37. The two thresholds below were chosen using the separate 26-case validation set.

| Decision on the same new test set | Detected / actual | False positives | False negatives | Precision | Recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed source voltage, current condition's limits | 64/481 | 11 | 417 | 85.3% | 13.3% | 0.612 |
| Same-bus historical class mode | 190/481 | 135 | 291 | 58.5% | 39.5% | 0.733 |
| Original features, highest-scoring class | 467/481 | 2,754 | 14 | 14.5% | 97.1% | 0.607 |
| Prior base context, highest-scoring class | 475/481 | 1,456 | 6 | 24.6% | 98.8% | 0.687 |
| Original features, validation cutoff 0.64608 | 444/481 | 2,121 | 37 | 17.3% | 92.3% | 0.631 |
| Prior base context, validation cutoff 0.84000 | 464/481 | 928 | 17 | 33.3% | 96.5% | 0.741 |

At their prespecified validation operating points, the prior-context model produced 56.2% fewer false alarms and missed 20 fewer excursions than the original inputs. Under intact conditions it found 233/241 with 424 false alarms. Following line openings it found 231/240 with 504 false alarms. Two out of three prior-context alerts were false alarms even after this improvement. The 481 bus outcomes occur within just 13 held-out operating families and cannot be interpreted as 481 independent planning studies.

### Reuse the selected ACTIVSg2000 checkpoint

Add `--model-output /tmp/activsg2000-prior-voltage.gmodel` to the paired experiment command to export the validation-selected enhanced model. Use a new report and checkpoint path. In this workspace the reference model and pinned source case are available in `GNN/runs/reference/ieee/`. On a fresh checkout, obtain the source file and regenerate the checkpoint using the commands above. The model package contains numeric tensors, learned train-only normalization, source and feature-code SHA-256s, feature order, positive decision cutoff, criteria, training group IDs and selected epoch.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m GNN.predict_activs \
  --model GNN/runs/reference/ieee/activsg2000-prior-voltage.gmodel \
  --source-case GNN/runs/reference/ieee/case_ACTIVSg2000.m \
  --seed 12345 --index 0 --condition line-open \
  --output /tmp/activsg2000-scheduled-voltage.csv
```

Scoring loads and verifies the public source case, solves its fixed intact reference, and reconstructs the requested random load, dispatch and optional line opening directly from seed and group index. The requested operating point is scored before any solve of that operating point. Each eligible bus is identified by its original MATPOWER bus number. The line-opening field, when populated, is the one-based original MATPOWER branch row. Outputs identify whether the group belonged to a fitting/validation/test partition, the prior base voltage, uncalibrated GNN score, full-precision validation cutoff and predicted violation. The positive decision includes equality to the selected score cutoff. The model emits a class decision and an uncalibrated score at each bus. The prior intact voltage column is a reference value rather than a forecast of the new scheduled voltage.

Add `--verify-ac` to run the independent target AC solve and attach actual pu values and labels when it meets the benchmark's acceptance checks. Rejected solves retain the pre-solve predictions and their rejection status. Without this option, convergence, supply and slack feasibility of the requested operating point are unknown.

The Streamlit **Transmission screen** displays the number of held-out misses and false alerts when the training report is installed as `ieee/replay/activsg2000-prior-voltage.json` beneath the study directory. The page checks the case and checkpoint hashes before displaying these results.

The saved 75,753-byte checkpoint has SHA-256 `bf86cfef8b3d1d06a13f86e96be510b9ffbff1977016bb3a267edc4536ac21d0`. Replaying the fit reproduced all 160 scenario records, the split groups, selected epochs, training normalizations, validation cutoffs and held-out confusion matrices exactly. For the fresh seed 12345, group 0, line-open example above, 1,551 source buses were eligible. Both CLI modes produced identical pre-solve scores and 67 flags. AC verification found 43 voltage excursions, with 35 detected, eight missed and 32 false positives. This is one new synthetic operating point.
