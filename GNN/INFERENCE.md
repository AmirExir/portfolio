# Exporting a selected model and scoring scenarios

## Screen a working case in AEGLab

Choose **Graph learning → Screen a network → Working case**. The two fixed-topology feeder checkpoints support Oberrhein and CIGRE MV. Select bus voltage or branch thermal loading, keep **Verify against AC power flow** checked, then select **Run GNN on working case**. Verification uses the same working dispatch, including supported load and static-generation edits. An equipment outage changes the topology and requires a separate AC study. **Open prediction on one-line** shows the working prediction in the network view. Select an equipment row to locate that specific bus or branch.

The compute selector lists backends detected by the server's PyTorch runtime, preferring CUDA, then Apple Metal, then CPU. The graph correction uses float32 on the selected device. Input preparation, the radial base estimate, and the independent pandapower AC solve use the CPU. The results record the execution device, model and source fingerprints. **Transmission voltage** and **Transmission thermal** run their own source-matched classifiers on public ACTIVSg2000 dispatches.

To reproduce an overload example, choose **Feeder dispatch** with `mv_oberrhein-thermal.gmodel`, seed **1803**, index **195**, and AC verification. This dispatch has the highest demand in the checkpoint's held-out test split. Across 318 assessed lines and transformers, the GNN detected all 58 AC overloads and flagged one additional asset. Transformer `trafo:66` reached 131.22% of rated current in AC and 131.70% in the prediction. Select **Show screened network** to inspect that dispatch, or download the equipment CSV. Accuracy was 99.69% and violation-class F1 was 0.991 for this single dispatch. The **Benchmarks** view reports performance across held-out scenarios.

## Verify CUDA on the study computer

From the repository root, use the Python environment that launches AEGLab. With that environment active, run `python -m GNN.gnn_runtime_check --device cuda`. The command runs the bundled Texas voltage GNN on the intact synthetic case, checks every monitored bus score and alert decision against the same checkpoint on CPU, and prints the device name, PyTorch and CUDA build versions, and case and model hashes. An unavailable device or a failed comparison exits with an error. Use `--device mps` for an Apple GPU or `--device cpu` for a CPU installation check. This checks numerical agreement between backends on one operating point. For model accuracy, use AEGLab’s independent AC verification.

In the native and Streamlit **Interconnection** studies, choose the displayed **NVIDIA CUDA** device for the Texas profile voltage screen or a supported selected-hour GNN comparison. The case, feature preparation and AC verification run on the study computer’s CPU. Local Streamlit can use that computer’s GPU. When you open a remotely hosted app, the available devices belong to its server. The exported study records the hardware and backend used for inference.

## Export a trained classifier

After training, **Evaluation** in Streamlit offers the model package, the evaluation report, and predictions for a selected held-out scenario. The training CLI exposes the same checkpoint. Keep its evaluation report alongside the model.

```sh
.venv/bin/python -m GNN.gnn_clean --mode thermal --model auto --use_relu \
  --data-dir /path/to/labeled-study --require-traceable --epochs 50 \
  --report /tmp/thermal-report.json --save-model /tmp/thermal.gmodel
.venv/bin/python -m GNN.predict --model /tmp/thermal.gmodel \
  --data-dir /path/to/pre-study-scenarios --output /tmp/thermal-predictions.csv
```

## Prepare pre-study inputs

Use the same v1 raw physical schema as the labeled training study. The input directory contains `bus_scenarios.csv`, `edge_scenarios.csv` and `prediction_manifest.json`. The prediction manifest uses a distinct filename so a future scenario can be described before a solver runs.

1. In the bus CSV supply `scenario`, `bus`, `load_MW`, `p_inj_mw`, `load_Mvar` and `q_inj_mvar`. Use the case owner's scheduled injection convention and retain equipment IDs, including leading zeros.
2. In the branch CSV supply `scenario`, `branch_id`, `from_bus`, `to_bus`, `in_service`, `x_pu`, `length_km`, `normal_rating_mva` and `emergency_rating_mva`. Preserve parallel circuits and explicit open branches. The model scores only active branches in thermal mode.
3. In the manifest supply the raw study's schema version, data kind, full units dictionary, preprocessing declaration, class thresholds and criteria source. Give this input batch its own dataset ID and source description. Declare that its predictors were available before the study. Record fresh SHA-256 hashes of both input CSVs. For example, `shasum -a 256 bus_scenarios.csv edge_scenarios.csv` prints these values on macOS.
4. For each CSV scenario ID provide the original `source_case` and `source_case_sha256`, `topology_assumptions`, `load_dispatch_assumptions`, `condition`, `contingency_definition` and `rating_basis`. A compatible prediction must use a base-case hash, condition and rating-basis combination present in the training split. The study owner declares those identities. This check cannot establish accuracy on a changed operating point or a new contingency within the same case.

Class labels, solved voltage, branch flow, convergence, solver timestamps and split groups are unnecessary for prediction. Shared code constructs training and prediction features in the same order. A complete schema and the meaning of physical thresholds are in the [GNN guide](README.md). An executable example creates a pre-study snapshot from a deterministic two-bus fixture in [the inference tests](tests/test_inference.py).

## Output and replay

Each CSV row identifies the scenario, bus or branch, classification mode, predicted class and softmax score for each class. Scores are uncalibrated. In a raw model, ascending class IDs refer to the threshold bins recorded in the package. A voltage class at either end of the range may matter. Interpret classes against the chosen study criteria. Each row carries the model SHA-256, inference input hashes and UTC execution timestamp.

For the bundled data, the upstream physical transform and threshold definitions are unknown. A packaged demo model can replay its exact training-source files with `--data-dir GNN`. All 200 source scenarios are included in that replay, across training, validation and test splits. Use the separately saved report or the Streamlit held-out selector for evaluation. New physical scenarios require a model trained on a traceable raw study. The separate public AC benchmark uses its own binary labels and equipment schema.

The versioned `.gmodel` package contains an inspectable `contract.json` and little-endian numeric tensors, including training normalization. Loading checks the architecture, tensor keys, sizes, finite values and positive scales. Use the project dependency versions recorded in the evaluation. Keep model packages and case-derived output files with the study owner. The predictor runs locally on CPU and processes the input snapshot in memory.

Run the round-trip and schema checks with:

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m unittest GNN.tests.test_inference -v
```

## Optional same-grid equipment history

Enable **Blend equipment history** in the training controls under **Graph learning → Train a model**, or add `--entity-history` to training. The normal GNN evaluation remains in the JSON report. The separate `entity_history_blend` entry records validation candidates, the selected weight, held-out metrics, and performance on entities whose test class differs from their training majority.

The fit uses only labeled training entities. Identity combines the source case and a bus or branch key. Bundled thermal data pool parallel records with the same unordered pair of endpoints because persistent circuit IDs are unavailable. For a matched entity, the predictor combines its observed training class frequencies with GNN softmax scores. Five history weights (0, 0.25, 0.50, 0.75, 1) compete on validation macro F1 after checkpoint selection. Ties favor the lowest history weight. New equipment within an accepted input case uses the GNN scores. A version 2 package carries the counts and the selected weight. Its CSV marks each match and the applied weight. It also retains the original GNN class and flags rows where blending changed the predicted class, so a reviewer can inspect disagreement.

The bundled comparison used seed 42, 40 epochs, 16 scenarios per batch, ReLU and validation selection between GCN and residual GraphSAGE. Each mode selected the residual architecture. All 4,720 voltage and 6,839 active thermal test rows matched a training identity. The seed-42 split had already been examined in project development.

| Held-out measure | Voltage | Thermal |
| --- | ---: | ---: |
| Plain selected GNN macro F1 | 0.8945 | 0.7934 |
| Training-history-only macro F1 | 0.9485 | 0.8085 |
| Selected history weight | 100% | 50% |
| Selected blend macro F1 | 0.9485 | 0.8410 |
| Selected blend accuracy | 95.97% | 95.22% |
| Test entities differing from their historical majority | 190 | 399 |
| Plain GNN accuracy on those differing rows | 31.05% | 37.09% |
| Selected blend accuracy on those differing rows | 0.00% | 32.33% |

The 100% history choice for voltage repeated the usual class at every matched bus and missed all 190 deviations. Thermal history improved overall macro F1 while reducing the fraction of different-than-usual outcomes detected. These measurements establish how the models classify this specific collection of source labels. Physical voltage and thermal prediction in a new grid requires independently measured or solved results.
