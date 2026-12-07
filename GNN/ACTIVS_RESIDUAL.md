# Predicting transmission branch loading from a scheduled dispatch

## Research question

Does learning a continuous correction to a known AC base and an incremental DC power flow improve thermal screening on the same 2,000-bus transmission scenarios used to test the earlier classifier? ACTIVSg2000 is a synthetic Texas-footprint grid with 3,206 branches and 28 load zones. Each result here describes intact operation under the specified randomized load and dispatch profile. [Texas A&M case description](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000/) · [Pinned MATPOWER 8.1 source](https://github.com/MATPOWER/matpower/blob/8.1/data/case_ACTIVSg2000.m)

The earlier transmission GNN already consumed a physics estimate and used residual connections within its network. Its loss used binary overload labels. The new model learns signed corrections to estimated MW and Mvar at both ends of each branch. AEGLab derives MVA at each terminal and compares the larger value with the branch's source continuous rating. A correction in Mvar can therefore change which end limits a circuit. [Earlier classifier and sampling rules](ACTIVS_THERMAL.md)

## Paired cases and inputs

The archived confirmation contained branch overload identities and the peak loading for each accepted operating point. We regenerated the continuous terminal values with the same pandapower Newton–Raphson solve, including generator Q limits and distributed MW balancing. Each regenerated case had to match the archived total demand, overloaded branch identities and peak loading. All 365 accepted cases matched. The other 235 original draws failed convergence. Their outcomes remain in the source archive. [Archived 600 draws](demo/ieee/thermal/activsg2000-confirmation.json.gz)

| Original split | Dispatches | Branch observations | AC overloads |
| --- | ---: | ---: | ---: |
| Train | 219 | 702,114 | 35 |
| Validation | 73 | 234,038 | 19 |
| Test | 73 | 234,038 | 12 |

Each graph contains one node per source circuit. Circuits that share a bus exchange messages. The 46 features include the original scheduled endpoint inputs, continuous ratings, terminal power priors, branch resistance and reactance, base voltage magnitudes, incremental angle estimates, and zonal and total scheduled load and generation. The sparse DC solve applies the effect of injection changes on branch MW without storing a dense PTDF matrix. Terminal Mvar starts from the intact AC base. Each source transformer-equivalent branch has a fixed unit tap in this case. Scenario-end AC voltage, dispatch adjustments and flows supply evaluation checks and targets only. [Feature implementation](activs_residual_data.py)

For each branch, terminal MW and Mvar are positive into the branch at their respective terminals. Loading is 100 times the larger of the two terminal MVA magnitudes divided by source rate A in MVA. The physical criterion is strictly above 100% by more than 0.00000001 percentage point. A second, separately labeled review threshold is selected on validation. The trained model supplies estimates for the specified dispatch. AC verification also checks convergence, balance and generator limits.

## Independent confirmation protocol

The original test was already public. We therefore fixed a second experiment before fitting the new models. With seed 12072601 we used indices 0–95 for an ordinary sample, then the first 32 subsequent draws having scheduled system load of at least 108% of base. The original generator caps the system load at 112%. Higher-demand cases are selected before observing AC convergence or loading. Score these two groups separately, report every solve status, and evaluate thermal accuracy only where AC produced an accepted solution. Positive error reductions mean smaller absolute loading errors. The percentile intervals resample whole dispatches, keeping all branches of a dispatch together. [Confirmation code](activs_residual_confirmation.py)

## Interpreting the feeder comparison

In the 320-bus Oberrhein held-out experiment, the radial thermal approximation had a mean absolute loading error of 2.483 percentage points. The grid-context GNN achieved 0.195, a 92.1% relative reduction. The feeder used rated current and a different dispatch distribution. The transmission study uses source MVA ratings, a meshed topology and a much rarer overload class. The paired transmission comparison and its simple regression baselines address a question that those two separate benchmarks cannot resolve. [Feeder results](RESULTS.md)

## Model comparison on the original holdout

All regressors used continuous AC terminal targets. The global ridge baseline fits one linear correction across the grid. The branch ridge baseline fits a separate correction for each circuit using only its training dispatches. Two GraphSAGE candidates use mean-neighbor aggregation and grid-wide context. One starts directly from the physics estimate and one starts from branch ridge. Candidate selection and early stopping used validation loading MAE. The selected candidate was branch ridge plus GraphSAGE at epoch 35. All weights, normalizers and review thresholds were frozen before reading test targets. The original classifier supplies a score only.

| Method | Loading MAE (pp) | MAE on AC 90–110% (pp) | Review cutoff | Correct alerts | False alerts | Misses | Overload F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original binary GraphSAGE | — | — | 0.977327 score | 10 | 288 | 2 | 0.065 |
| Base AC + incremental DC | 0.531 | 1.738 | 97.9614% | 9 | 2 | 3 | 0.783 |
| Global ridge correction | 0.531 | 1.580 | 98.5286% | 10 | 2 | 2 | 0.833 |
| GraphSAGE correction to physics | 0.419 | 0.927 | 100.3795% | 9 | 0 | 3 | 0.857 |
| Branch ridge correction | 0.214 | 0.537 | 99.5361% | 11 | 1 | 1 | 0.917 |
| Branch ridge + GraphSAGE | **0.211** | **0.510** | **99.6689%** | **12** | **1** | **0** | **0.960** |

With the same physical threshold of **100%** for all continuous estimates, the DC prior detected 7 of 12 overloads with zero false alarms. Branch ridge and the combined model each detected 9 of 12 with zero false alarms. The lower validation-selected review thresholds in the table identify additional candidates for AC verification. The actual AC overload criterion stays at 100% for every row. There were 268 branch observations with AC loading between 90% and 110% of rate A, and just seven independent test dispatches contained overloads. [Machine-readable evaluation](demo/ieee/thermal/residual-evaluation.json)

The selected model cut overall loading error by 60.3% versus the physics prior. Branch ridge alone cut it by 59.7%. GraphSAGE alone improved on physics by 21.0%. Adding GraphSAGE to the stronger branch ridge baseline gave a further 1.5% reduction relative to ridge. The largest reduction in terminal-component error came from reactive power. At the receiving terminal the DC prior averaged 7.26 Mvar absolute error and the combined model averaged 2.34 Mvar. A fixed topology gives the linear method repeated observations of each circuit. Re-fitting this comparison on unseen topologies would answer a different question.

![AC and model loading at both ends of the decision range for two thermal estimates](../assets/images/gnn-transmission-residual.png)

## Frozen-checkpoint results on fresh dispatches

Both cutoffs came from the original validation split. The ordinary and higher-demand cohorts have different sampling distributions. Every nonconverged draw is counted below. Neither the regression scores nor model explanations assign a thermal truth label to those draws.

| Fresh panel | AC accepted / attempted | AC overloads | DC / model loading MAE (pp) | Model at 100%: TP / FP / FN | Model at review cutoff: TP / FP / FN | Review F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary draw | 57 / 96 | 10 | 0.478 / 0.196 | 10 / 1 / 0 | 10 / 3 / 0 | 0.870 |
| Higher demand (108–112% of base) | 13 / 32 | 27 | 0.755 / 0.274 | 26 / 0 / 1 | 26 / 0 / 1 | 0.981 |

At its own frozen review cutoff, the DC approximation detected 7 of 10 overloads with one false alarm in the ordinary sample and 16 of 27 with zero false alarms in the higher-demand sample. The original classifier detected 6 of 10 with 238 false alarms and 21 of 27 with 152 false alarms, respectively. The ordinary sample demonstrates the tradeoff in the lower review threshold: it added two false alarms and caught the same ten overloads. At the physical threshold its F1 was 0.952. The conditional higher-demand sample had only 13 accepted dispatches. These results measure the specified generator under fixed topology and commitment. [Fresh AC report with all attempted indices and statuses](demo/ieee/thermal/residual-fresh.json)

Across the original 73 test dispatches, the paired reduction in loading MAE was 0.320 percentage points (dispatch-bootstrap 95% percentile interval 0.294–0.347). Corresponding fresh reductions were 0.282 (0.256–0.311) for the ordinary sample and 0.481 (0.432–0.529) for higher demand. These intervals describe conditional loading error on this source case. [Independent original-test replay](demo/ieee/thermal/residual-original.json)

**Engineering limitation.** Each source circuit has positive series resistance, so its two terminal MW readings should sum to a nonnegative real loss, apart from numerical precision. The model predicted sums below −0.01 MW on 4,043 of the 234,038 historical test observations (1.73%). The minimum was −2.13 MW. AC had zero such observations. AEGLab exposes the signed estimates and flags this diagnostic for AC review. The graph model estimates terminal flows without enforcing exact AC power balance. Transmission outages, tap changes and transfer to another network require separate validation.

**Try one borderline branch.** Open the thermal residual screen, enter seed **731205** and index **152**, enable AC verification and run the screen. Original source branch **2389**, buses **7078–7077**, has a 220 MVA rate A. The DC estimate is **97.715%**, the model estimates **99.770%**, and AC gives **100.078%**. The estimate falls below the physical limit and above the review threshold. [Open the residual screen](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab?study=tx-thermal-residual)

## Reproduce the experiment

From the repository root, use a Python environment with `GNN/requirements.txt`. Use a new output directory. The default case, classifier, and 600 archived draw records are packaged with the project. The replay writes compressed numeric arrays locally. [Canonical manifest and hashes for the 365 training, validation and test scenarios](demo/ieee/thermal/residual-replay-manifest.json.gz)

```sh
python -m GNN.activs_residual_replay --workers 4 --output study-replay
python -m GNN.activs_residual_training --data study-replay \
  --classifier GNN/demo/ieee/thermal/activsg2000-thermal.gmodel \
  --device mps --epochs 35 --threads 4 \
  --checkpoint study-model.gmodel --report study-evaluation.json
python -m GNN.activs_residual_confirmation --panel original --checkpoint study-model.gmodel \
  --output original-check.json --figure loading-comparison.png
python -m GNN.activs_residual_confirmation --panel fresh --checkpoint study-model.gmodel \
  --output fresh-check.json
```

The published run used Apple Metal through PyTorch 2.8.0. Model fitting and evaluation took 29.74 seconds after the AC replay had finished. `--device cpu` and `--device cuda` select the corresponding PyTorch backends on compatible hosts. Two independently materialized replays produced identical bytes for all 365 per-dispatch arrays and the shared network arrays. Report timestamps identify each execution. The inference checkpoint pins the case, ordered branch identities and the source code that constructs the inputs. [Numeric checkpoint](demo/ieee/thermal/activsg2000-thermal-residual.gmodel)
