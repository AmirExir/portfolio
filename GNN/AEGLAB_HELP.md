# AEGLab user guide

## Start here

Advanced Engineering Graph Lab (AEGLab) combines a network editor, graph neural network screening and electrical studies. The opening one-line shows a solved 320-bus Oberrhein feeder. To use your own power-flow case, choose **Steady state → Open study files**. Select the primary network file under **Open a case file** and choose **Open uploaded case**. Use the local Mac launcher for private cases. Browser uploads are processed on the selected server.

If you know the producing software, open **Project → Vendor cases** and choose **PSS®E**, **PSCAD**, **GE PSLF**, **PowerWorld** or **ASPEN OneLiner**. For instructions on an extension, use the vendor's topic in this Help menu.

To use the native Python interface on your Mac, start **GNN/Open AEGLab Desktop.command**. Its File menu opens local cases and each study opens its own model and event inputs. [Desktop installation and walkthrough](https://github.com/AmirExir/portfolio/blob/main/GNN/AEGLAB_DESKTOP.md)

| What do you want to calculate? | Engine available through AEGLab | Input to start with |
| --- | --- | --- |
| Balanced steady-state bus voltages and branch flows | Included pandapower Newton–Raphson solver on CPU | Supported AC network case |
| Independent N−1 outages | Same AC solver, with an intact base and a separate solution per outage | Same network, plus selected equipment or a supported CON/CSV |
| Electromechanical dynamics | Optional open-source ANDES on CPU. The hosted example includes recorded results. | Matched supported PSS®E RAW and DYR, plus GUI controls or a single-fault IDV or numeric psspy event file |
| Electromagnetic transients (EMT) | Included linear RLC solver on CPU, or an optional native PSCAD/EMTDC installation | CIR/NET for the included solver, or a registered PSCAD project for native execution |
| Initial symmetrical short-circuit currents | Included sequence-network solver on CPU, or licensed ASPEN OneLiner on Windows | Supported full OLX for the included solver, or OLR with its applicable changes for OneLiner |
| Voltage or thermal predictions | PyTorch GNN on an available GPU or CPU | A case and operating point covered by the trained checkpoint |

**For an interview:** “I built AEGLab to test how well a graph neural network can flag voltage and thermal problems. I can select a bus, inspect the surrounding network, run a prediction on a supported feeder and verify it with an independent AC power flow. I can also run outage studies and selected dynamics, EMT and fault examples. Each result identifies its source case, solver and assumptions.”

**Does every study use AI?** The GNN estimates voltage or loading. The power-flow, dynamics, EMT and fault engines calculate their own physical quantities. Select **Verify against AC power flow** to compare the two methods at the same dispatch.

**Can I drop in a new utility case and trust the trained model?** A compatible case can qualify for an AC solve immediately. Extending a trained model to a new network requires matched equipment, reference solutions and held-out testing. [Benchmark evidence](https://amirexirpe.com/gnn-study.html#results)

## Steady state

1. Choose **Open study files**. Open a public library case, or select a supported PSS®E RAW, GE PSLF EPC, MATPOWER v2 M or the verified PowerWorld AUX example. An AEGLab working copy uses `.aegcase`.
2. Use the table beside the drawing to select a bus or branch. **Bus view** inspects local terminals. **Open one-line** and **Grow one hop** draw nearby connections. Use **Network data** to edit supported status or setpoint fields on the working copy.
3. Click **Run AC power flow**. Under **AC results**, inspect convergence, unsupplied buses, voltage in pu and branch loading in percent of the applied rating. MW/Mvar at each end retain the terminal sign. Missing ratings leave the thermal check unassessed.
4. **Save As** saves case inputs and edits in an offered format. Use the CSV and JSON downloads in **AC results** for calculated readings. A changed working case needs a new solve.

If a file opens a source-inventory or vendor document view, use its own commands. For example, newer RAW revisions open for inspection and load edits. Check the PSS®E topic for the revision boundary.

### Open and edit an equipment record

Double-click a row in **Network data** or a bus, circuit or device symbol on the one-line. On a touchscreen, select the record and choose **Properties**. In a table, focus a row and press Enter. The dialog identifies the original equipment and terminal buses. **Apply changes** updates the working case. Use **Run AC power flow** to calculate fresh values or **Undo last edit** in Network data to reverse the change.

| Equipment | Working properties and interpretation |
| --- | --- |
| Bus or switch | Change the display name and bus service state or switch position. The source bus number, circuit ID and connections retain their identity. |
| Load | Enter MW and Mvar, or enter positive consuming MW and a power-factor magnitude with a leading or lagging direction. For example, 80 MW at 0.8 lagging gives 60 Mvar demand. Leading gives −60 Mvar. The solved injection table uses the opposite sign for demand. |
| Regulated generator or reference source | Edit eligible MW setpoints, regulated voltage in pu and available P/Q bounds in MW/Mvar. The reference machine supplies the balancing power. A capability limit is separate from dispatch and from the solved output. |
| Fixed-power generation or shunt | Edit available P and Q inputs. Fixed shunt power is specified at nominal voltage. A voltage-dependent shunt's solved Mvar varies with bus voltage. |
| Line, transformer or equivalent impedance | Use the fields and base shown for the actual solver element. A physical line may expose km, Ω/km and nF/km. A two-winding transformer may expose impedance percentages. Converted equivalents use their modeled impedances. Review the source record for ratings and identifiers. |

A **working name** is an alias. Use a portable **.aegcase** to carry the full set of supported edits. Native RAW or EPC export depends on whether the source revision and record layout can represent the requested edits. Blank generator limits mean unspecified. Equipment under a capability curve or tabular controller can have a narrower list of editable fields.

In **PSS®E** and **GE PSLF**, bus names, electrical IDs and generator controls depend on the source format. AEGLab retains the source identifiers when it builds a working copy. In **PowerWorld**, MW dispatch, generator limits and voltage regulation have distinct controls. Its loads can include constant-power, constant-current and impedance components. AEGLab exposes the working solver inputs for each supported conversion. [PowerWorld's PSS®E and PSLF format comparison](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Differences_In_File_Formats.htm) · [Generator controls](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Generator_Information_Power_and_Voltage_Control.htm) · [Load fields](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Load_Display_Objects.htm)

In **PSCAD**, double-click a component in an open project to inspect its native parameters and edit supported numeric literals with their original units. In **ASPEN OneLiner**, fault calculations require sequence impedances and grounding data. The portable AEGLab fault study opens the source OLX inventory and takes fault conditions as study inputs. [PSCAD component properties](https://www.pscad.com/webhelp-v502-ol/PSCAD/Features_and_Operations/Components_and_Modules/Editing_Component_Properties.htm) · [ASPEN equipment inspection](https://www1.aspeninc.com/man/1lv15/81shortcutsforthemainwindow.htm) · [ASPEN sequence data](https://www1.aspeninc.com/man/1lv15/addingequipment.htm)

## Interconnection

Use **Steady state → Interconnection** in the browser or **Study → Interconnection planning** in the Python desktop. Open a supported AC case, choose a point of interconnection by its source bus number, enter the proposed peak MW and lagging power factor, and select any independent circuit outages to study. The intact working network is always included.

**Try the teaching case.** Open **Three-bus teaching case · PSS®E RAW**. Choose bus **330**, **40 MW**, **0.95** power factor, the six-hour example and outage **line:101:205:A**. Run the study and inspect hour **4**. Compare the no-project values and project values for transformer **205–330 T1** and remaining line **101–205 B**. Select the corresponding network state to see where those elements sit on the drawing.

**Hourly inputs.** Supply a UTF-8 CSV up to 2 MiB with the following columns. One row represents one hour. Hours start at 1 and run consecutively, up to 8,784. The background factor scales the active and reactive demand of existing loads after working edits and source scaling. The project fraction ranges from zero to one and multiplies the proposed peak. AEGLab adds the resulting constant-PQ load at the selected bus. By default, non-reference generators retain their working schedules and the reference source balances the change in demand and losses.

```csv
hour,background_factor,project_fraction
1,0.80,0.25
2,0.85,0.50
3,0.90,0.75
4,1.00,1.00
```

**Reading the results.** Each row pairs two AC solves at the same background load and outage. The constraint table identifies new, worsened, unchanged, improved and resolved violations by source ID. Generator and reference P/Q bounds are included when specified in the case. Voltage limits, thermal thresholds and post-contingency ratings come from the active study criteria. Missing applicable ratings, loss of supply and failed solves can make a state indeterminate. Check the diagnostics and coverage before interpreting the counts. Exact repeats reuse prior evaluations within the run.

**Flexible load and storage.** AEGLab tests 100%, 75%, 50%, 25% and 0% of each hour's requested load at the stated power factor. The hourly schedule gives the largest tested MW level that passes in every selected state. A blank means no common tested level could be verified. The schedule is limited to those discrete levels and outages. Storage estimates assume a fully charged, co-located inverter that supplies the same MW and Mvar as the verified reduction, with no recharge over the modeled period. The results give peak MW, peak inverter MVA and usable AC-terminal MWh. Battery nameplate capacity and a repeatable charging schedule require losses, reserve and charging studies.

**Circuit and cost comparisons.** For an MVA-rated circuit, enter a hypothetical rating increase and rerun the study. AEGLab changes the qualified continuous and, where present, emergency rating on a study copy. Impedance and dispatch follow the original model. Establish the achievable rating separately for a proposed physical upgrade. Optional costs use the installed amounts and energy or curtailment prices you enter. Totals combine one-time costs and the modeled hours only. The options can serve different amounts of customer energy. Unknown prices stay blank.

**GNN verification.** On CIGRE MV and Oberrhein, compare the intact project hour's voltage and thermal predictions against AC. On the original ACTIVSg2000 network, compare voltage alerts above 100 kV for an intact hour or a selected line outage using the checkpoint's voltage bands. For a supported intact project bus with an existing constant-PQ load, AEGLab also compares the transmission GNN's terminal-flow-derived loading against AC and the base-AC-plus-incremental-DC estimate. The device selector lists the available PyTorch backends. The curtailment schedule and the rating sensitivity use CPU AC power flow.

**Try the Texas GPU study.** Open the public **ACTIVSg2000 synthetic Texas** case and choose **Interconnection**. Use bus **2132**, **24 MW**, **0.95 lagging** and outage **branch:1**. Start with **Synthetic Texas year** and the voltage GNN screen. It batches 8,760 distinct hourly dispatches on the original 2,000-bus topology and on the selected line-out topology. The synthetic profile ramps the project from 75% to 100% and varies the background sinusoidally by ±1.5%. Each result identifies the count of flagged buses and the highest-scoring bus. The JSON includes the full set of flagged source IDs. Use AC to investigate a candidate. **Texas project hour** uses a flat background multiplier of 1 and the full 24 MW request.

**Choose a generator dispatch.** The original ACTIVSg2000 case offers two scenarios in the browser and desktop. **Fixed generation** keeps the default schedules. **Share MW by headroom** distributes the change in active power across online non-reference units, including additional fixed-PQ units at regulated buses. Use fixed generation for a case with service or parameter edits. The selection applies to screening, AC verification, hourly delivery, relief checks and rating sensitivity.

For headroom sharing, the target change in generation is `base generation MW × (background factor − 1 + project MW / base demand MW)`. This uses the source generation-to-demand ratio to estimate losses before solving. An increase is proportional to each unit's unused MW up to its maximum. A decrease is proportional to its MW above minimum. The reference keeps its base target and absorbs the residual in the AC solution. An infeasible request stops the study with the required and available MW. The study preserves unit commitment, voltage controls and offline units. It models independent snapshots without ramp constraints, reserve requirements or economic optimization.

The no-project case and each tested project load have their own schedules. The same schedule is used intact and after each selected outage. The GNN receives the proposed schedule before AC verification. Headroom exports include the MW change, count of changed units and a fingerprint of the online MW vector in source order, including the reference target. A different schedule requires a fresh screen. The browser's **Generator outputs and capability limits** table lists the base setpoints and solved MW and Mvar for the selected state.

**Verify a sample of the Texas voltage screen.** After screening, choose **Verify sampled hours with AC** in the browser or **Verify sample with AC** in the desktop. For the 48-hour evaluation, enter **48** hours and seed **2026**. The sampler draws hours uniformly without replacement, independently of predicted alerts. It compares the saved GNN decisions with fresh CPU power flows at the same project demand, background load and topology. Each selected hour gets an intact solve and one solve for each selected outage. The export records the exact hours, original bus IDs, solver settings, reference-source injections and capability bounds, and case and checkpoint fingerprints.

Read the accepted and rejected state counts before interpreting precision, recall or F1. An accepted voltage reference requires full supply, convergence, positive finite voltages, complete reference-source readings and bounds, and no declared source MW or Mvar violations. Headroom sharing also requires complete solved readings for all scheduled units. Each scored observation is one monitored bus in one accepted hour and topology. The baseline uses the original intact bus voltages with the voltage band for the topology being checked. Project MW feasibility also depends on thermal limits and the other planning constraints.

**Compare the two scenarios.** Run the synthetic year and export the sample verification JSON once per dispatch, with the same seed, inputs and device. Save the files as `fixed.json` and `headroom.json`. From the repository root, run the following command. Choose a new output name for each comparison.

```sh
python -m GNN.aeg_dispatch_comparison fixed.json headroom.json --output comparison.json
```

The comparison checks study settings and sampled inputs, then computes both overall and matched results. The following CPU run on December 12, 2026 used the 48 hours above, bus 2132, 24 MW, 0.95 lagging, the intact network and **branch:1** out. The voltage screen used 1,551 buses above 100 kV, a 0.95–1.05 pu intact band and a 0.90–1.05 pu outage band. Each dispatch produced 96 converged AC states. With fixed generation, 60 exceeded the reference generator's 406.29–1,354.30 MW range. With sharing, that generator supplied 1,208.41–1,245.57 MW across the sample.

| Dispatch and scoring scope | States scored | GNN detections | Missed | False alerts | GNN F1 | Intact baseline F1 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed, all accepted | 36 | 196 of 199 | 3 | 204 | 0.654 | 0.704 |
| Shared, all accepted | 96 | 513 of 513 | 0 | 375 | 0.732 | 0.654 |
| Shared, only states also accepted under fixed dispatch | 36 | 191 of 191 | 0 | 209 | 0.646 | 0.722 |

Sharing increased coverage from 18 to 48 hours with both states accepted. On the 36 common states, the changed generation pattern also changed the AC violations. The GNN missed fewer and raised five more false alerts. Its matched F1 decreased slightly. The sample does not establish full-year accuracy or project deliverability.

In the flat-background, full-request example with **Fixed generation**, the intact AC solution loaded **branch:291** to **151.77%**. The thermal GNN found that overload with zero false alerts. Its mean loading error across the 3,206 circuits was **0.108 percentage points** and the physics estimate's was **0.012 percentage points**. On the same hour, AC identified three voltage violations among 1,551 monitored buses. The GNN detected all three and raised three additional alerts. The no-project intact case already had 14 monitored violations under the working criteria, and the study found no tested project MW level that cleared all constraints. These are single-hour comparisons on a deliberately stressed public case. Annual GPU output contains predicted candidates. Full-year AC agreement and transfer to other grids require their own measurements.

Use the hourly CSV for a state-by-state table or the JSON report for the complete input profile, working edits, criteria, source identity, solver metadata, state comparisons and common schedule. Electrical results describe independent steady-state snapshots. Studies of protection, stability and EMT use their own analyses and inputs.

## Contingencies

Choose **Open study files** for the AC base and its outage set. **Selected equipment** builds a study from the open case. **Contingency file** reads named events. **All circuits** offers an interactive sweep on eligible case sizes. Check the pre- and post-contingency voltage bands and rating period in **Study criteria**.

The one-line shows the selected outage while retaining the original working case. An in-service bus can be unsupplied after a circuit opens. In that case its connected sources have unavailable injections. A blank MW or Mvar reading is distinct from a measured zero. Review source limits and unsupplied load alongside voltage and circuit violations.

### CON and CSV definitions

A supported `.con` can list several named outages. Each `CONTINGENCY` block contains one `OPEN BRANCH FROM BUS … TO BUS … CKT …` action and a closing `END`. The two bus numbers and circuit ID must identify exactly one source branch. The dialog provides matching three-bus RAW and CON examples. For a case without original circuit IDs, use the two CSV columns `contingency,equipment_id`. **Download outage CSV example for this case** supplies IDs from the current model.

Select the events, then **Run selected contingencies**. Open an individual outage on the one-line or in its detailed results. A failed solve or an unsupplied bus needs separate review. The PSS®E section explains SUB, MON, DFX and ACC and the difference between a static outage and a timed dynamic event.

## Dynamics

**Dynamics → Open study files** takes the original RAW network and its matching DYR machine/control models. Select **Current PSS®E model files**. The dynamic one-line reads the RAW and the machine table reads the DYR. Choose **Fault controls** or attach a single-fault IDV or numeric psspy excerpt under **PSS®E event file**. A configured ANDES installation enables **Run uploaded dynamic study** for validated PTI 32/33 cases up to 150 buses using the supported GENCLS, GENROU, EXDC2 and TGOV1 models. Open the matching edited source if the operating point has changed.

The default applies a balanced three-phase fault at 1 s and clears to the intact network at 1.1 s. Set the application time, duration, stop time and R/X on the RAW MVA base in **Event timing and fault impedance**. The default ends at 12 s. A run with fewer than ten seconds after clearing reports the voltage-recovery window as unassessed. Eigenanalysis uses the initial, intact equilibrium. The local launcher uses an installed ANDES 2.0.0 environment. The standard web deployment bundles the recording and input readers. Fresh simulations require the separate ANDES environment. Select bus voltage, bus angle, rotor angle or rotor speed to view available channels. The **Recorded three-bus result** is offered for its exact example inputs and event settings. A fresh run is labeled **Live dynamic result**. See the PSS®E topic for timed scripts and user-written models. [ANDES input formats](https://docs.andes.app/en/stable/tutorials/05-data-and-formats.html)

## EMT

### Linear RLC circuit

Choose **Linear RLC circuit** and open a supported `.cir` or `.net`, or use the example. Click **Run free EMT** to calculate instantaneous node voltage in V and element current in A. The engine takes the netlist's resistors, inductors, capacitors, independent sources, timestep and stop time. It compares two timestep resolutions and exports waveform CSV and a study report. For a time-dependent disturbance, choose **Timed source pulse**. Select a DC or PWL source and enter an additive voltage or current offset, start, return and edge duration. AEGLab adds a finite ramp at both edges to the original waveform. **Download disturbed netlist** saves the exact derived circuit. Its report retains both original and solved netlist hashes. The circuit schematic and equipment table use the selected source network. This route requires no PSCAD installation. [Netlist syntax, supported components and analytical check](https://github.com/AmirExir/portfolio/blob/main/GNN/FREE_EMT.md)

### PSCAD project or channels

Select this option for an existing PSCAD project or simulation output. Opening a schematic reads its stored drawing. Opening recorded channels plots a previous run. Native execution builds and runs a registered case with its dependencies on a configured Windows installation. Choose the **PSCAD** help topic for file roles and the license distinction.

## Short circuit

Choose **Open study files** for a full ASPEN OLX or a native OneLiner OLR case. To try the included solver immediately, select the example, bus 102, a three-phase fault, 1 pu prefault voltage and zero fault impedance. **Run short circuit** gives about **1.6652 kA RMS per phase** for this specific 115 kV teaching case. The study exports per-phase phasors and a report.

The included solver builds sequence networks from supported lines and synchronous machines with explicit impedances. It solves three-phase, B–C, A-to-ground and B–C-to-ground bus faults. Ground faults also require the return path and zero-sequence data. You specify the positive-sequence prefault voltage magnitude at the faulted bus. Under **Pre-fault network condition**, choose **Intact** or one source line to open before the fault. The one-line draws the selected outage dashed, and the report records its GUID. A faulted island without an in-service synchronous source is reported as unsupplied for this solver. Native change sets use the OneLiner workflow below. [ASPEN classical fault options](https://www1.aspeninc.com/man/olx/34shortcircuitsolution.htm) Relay coordination, breaker duty and a general PSS®E SEQ import are outside this workflow. [Model assumptions and independent OpenDSS check](https://github.com/AmirExir/portfolio/blob/main/GNN/ASPEN_CASES.md)

## Graph learning

Choose **Working case** for an eligible intact feeder. Select the target and device, enable AC verification and run. Open the prediction on the one-line to see GNN estimates alongside the AC quantities. A seeded **Feeder dispatch** or **Transmission voltage/thermal** study uses its own sampled operating point. Select **Show screened network** for that dispatch. The seed and scenario index reproduce the draw for the same case and study profile.

Under **Transmission thermal**, choose **Terminal-flow regression (research)** to estimate MW, Mvar and MVA at both ends of each rated branch on the intact synthetic ACTIVSg2000 case. The model corrects a base-AC-plus-DC estimate. Loading uses the larger terminal MVA divided by source rate A. **Verify proposed dispatch with AC power flow** adds accepted AC readings, loading errors, false alarms and missed overloads. The network drawing colors the GNN's physical overload decision at 100% of rate A. The comparison table also shows a screening cutoff chosen on the validation data. Filter **Negative active-loss estimate** to inspect passive branches whose predicted terminal MW sum is below −0.01 MW. This diagnostic flags terminal powers for AC review. Use **Download all branch predictions** to export the source branch identifiers, model predictions, reference status and available AC measurements.

Use **Benchmarks** for held-out performance. Recall is the fraction of AC-confirmed violations the model found. Precision is the fraction of model alerts the AC reference confirmed. Violation F1 is their harmonic mean. Accuracy also counts equipment correctly classified as within limits, which can dominate in rare-overload studies. [Reproduce the screening examples](https://github.com/AmirExir/portfolio/blob/main/GNN/INFERENCE.md)

## PSS®E

### RAW, RAWX and SAV — power-flow network

A supported PTI revision 32/33 `.raw` can open as an editable AC case. Qualifying records carry source bus numbers, circuit IDs and service states into the pandapower solve. For eligible edits, a derived RAW patches input fields and preserves the original solution columns. Use **AC results** for the recalculated values.

Revision 34/35 `.raw` and revision 35 `.rawx` open for source inspection, constant-power load edits and native-copy export. Solve that copy in PSS®E for updated voltages and flows. Binary `.sav` is a native saved case. AEGLab can identify it in a file set. Export a compatible RAW from PSS®E for the portable AC workflow. [Revision and equipment limits](https://github.com/AmirExir/portfolio/blob/main/GNN/CASE_FORMATS.md)

### SUB, MON, CON, DFX and ACC — steady-state contingency analysis

In the conventional PSS®E ACCC workflow, `.sub` defines subsystems, `.mon` identifies monitored elements and `.con` describes contingencies. DFAX builds `.dfx` distribution-factor data from those inputs and a network case. ACCC uses the DFX and writes the `.acc` contingency solution output. AEGLab accepts the single-outage CON subset described under **Contingencies**. Monitoring and ratings are chosen in AEGLab. SUB/MON import, native DFX and ACC processing, and multi-action CON events require a different workflow. [Colorado State ACCC guide, illustrated file sequence](https://www.engr.colostate.edu/ECE461/labs/lab5_MultiACCC.pdf#page=8)

### DYR, DLL and SNP — dynamic models and initialization

A `.dyr` identifies machine, exciter, governor or other model parameters and their equipment. Keep it with the intended base case. Vendor user-written models can require a `.dll` compiled for the target PSS®E environment. A `.snp` preserves dynamic working data for a compatible restart with its corresponding network case. AEGLab inventories DYR declarations, DLL metadata and SNP identity. Its ANDES route uses the supported RAW/DYR pair. A separate private Windows PSS®E 35 worker checks loading of registered, matching RAW/SAV, DYR and ordered DLLs. This check produces a load report. Time-series simulation with those DLLs and replay of a native SNP remain native workflows. [PJM dynamic model package examples, p. 38](https://www.pjm.com/-/media/DotCom/planning/services-requests/pjm-dynamic-model-development-guidelines.ashx#page=38)

### IDV and PY — automation and timed disturbances

An `.idv` is a PSS®E response file and `.py` can drive PSS®E through Python APIs. The commands determine whether the file edits a network, applies and clears a timed fault, trips equipment or performs another operation. For example, PNNL’s DCAT manual assigns the initiating event to an IDV input and saves the resulting channel values in an OUT file. AEGLab reads a numeric subset of IDV as study data. Supply exactly three BAT_RUN commands bracketing a BAT_DIST_BUS_FAULT and BAT_DIST_CLEAR_FAULT 1. The first RUN time applies the fault, the second clears it and the third ends the study. The bus must match the RAW. Supply UNITS 1, BASEKV 0 and a finite fault admittance G + jB in MVA. AEGLab computes Z in pu as the RAW system MVA base divided by that complex admittance. The run uses ANDES integration and sampling. An unknown or extra command rejects the sequence. Native scripts with switching, multiple faults or Python logic require PSS®E. [Download a three-bus IDV example](https://raw.githubusercontent.com/AmirExir/portfolio/main/GNN/demo/psse/three_bus.idv) [PNNL DCAT 2.0 manual, p. 59, ControlFiles](https://www.osti.gov/servlets/purl/1569643#page=68) · [Siemens PSS®E automation course, §2.6](https://assets.ctfassets.net/17si5cpawjzf/42jk5bc1nJANhGqn1DJJGH/d2ab4fc952aef63f515a8fe6728321ef/SIE-GSW-U-PTI-PSS-E-Course-Catalog-EN-2025.pdf#page=11)

The PY reader accepts the same three RUN times, one bus fault and one clearance written as five positional calls to `psspy.run`, `psspy.dist_bus_fault` and `psspy.dist_clear_fault`. An optional leading `import psspy` is recognized as a declaration. Only numeric literals and a two-value fault admittance list or tuple are accepted. AEGLab reads the syntax tree without executing Python or importing psspy. Initialization, expressions, assignments, trips and other statements require the native environment. Attach one IDV or PY file per study. Download both equivalent example events from **Dynamics → Open study files → Example files**. [University of Houston example, fault application and clearing](https://rpglab.github.io/pdfs/documents/Procedure_for_Dynamic-Simulation-with-Fault_in_PSSE.pdf#page=7)

### SEQ, OUT and OUTX — fault inputs and dynamic outputs

A PSS®E `.seq` supplies sequence data for fault analysis. AEGLab can identify the attachment. Its portable short-circuit solver reads the required data from a supported ASPEN OLX. A native PSS®E `.out` or `.outx` holds dynamic channel output in a vendor binary format. Read those channels with compatible PSS®E tools. AEGLab exports its own dynamic channels to CSV. The PSCAD reader expects a different, ASCII OUT format paired with INF. [PSS®E sequence-file role](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Fault_Analysis_Dialog.htm) · [Siemens training, channel and snapshot formats, p. 15](https://descargas.indielec.com/Sesion_3_formacion_PSS.pdf#page=15)

## PSCAD

### PSCX, PSLX and PSWX — projects, libraries and workspaces

Open a `.pscx` case project or a `.pslx` library to inspect stored schematics and component parameters. Edit supported numeric literals and use **Save As** to write a checked native copy. A `.pswx` workspace refers to case/library projects by name. Attach the corresponding member files to open them. External source, library and object attachments can be inventoried. Their behavior depends on the original components and build environment. [PSCAD workspace and project organization](https://www.pscad.com/webhelp/PSCAD/The_Application_Environment/The_Workspace/The_Projects_Section.htm)

### INF, OUT and PSOUT — EMT results

Select the `.inf` channel index and all matching numbered ASCII `.out` blocks for one run to plot and export its time series. For binary `.psout`, export the channels to PSCAD ASCII first. Loading output files displays the existing calculation. [PSCAD EMTDC output formats](https://www.pscad.com/webhelp-v502-ol/PSCAD/Features_and_Operations/EMTDC_Output_Files.htm)

### Why native execution needs PSCAD

A PSCAD timed fault can use a fault component and a Timed Fault Logic setting for application time and duration in seconds. Open the corresponding project schematic, inspect the component and use supported numeric parameter edits to stage a change. A project can call master-library components, custom controls and compiled models. [PSCAD timed-fault settings](https://www.pscad.com/webhelp-pscad-v5.1.0-ol/Master_Library_Models/Breakers_And_Faults/Faults/fault_log.htm) PSCAD builds the project for EMTDC using a compatible Fortran compiler. AEGLab's Windows bridge calls PSCAD through its Automation Library for a registered, matching project. That requires an automation-capable licensed installation. The v5.1 Free Edition has size limits and excludes the Python Automation UI/Library. A compatible free GFortran compiler is available. AEGLab's independent linear RLC engine uses its own netlist and equations. Native Windows execution still needs project-specific validation. [PSCAD editions, §§3.2–3.3](https://www.pscad.com/knowledge-base/download/Getting%20Started%20PSCAD%20v5-1-0.pdf#page=5) · [Vendor compiler requirements](https://www.pscad.com/knowledge-base/article/743)

## ASPEN OneLiner

### OLX and OLR — fault study base

`.olx` is an XML export. **Short circuit** reads supported full v15 networks with the required sequence data. The vendor inspector can list additional record classes beyond those the fault engine solves. A binary `.olr` needs the optional licensed Windows OneLiner v15.8+ v15-series worker for native reading and fault calculation, or a full OLX export from OneLiner for the portable route. Native Windows qualification remains an installation-specific step. [ASPEN v15 file definitions, §11.1](https://www1.aspeninc.com/man/1lv15/111olxandadxdatafiles.htm)

### FLT — fault specifications

Open the full OLX with one v15 `.flt` under **Short circuit → Open study files**. Select a named fault from **ASPEN FLT event**, set prefault voltage, then run. The imported subset covers independent bolted bus faults (ABC, A–ground, BC–ground or B–C). Each single-record event matches the source bus by name and kV. Blank lines separate independent studies. The report retains the FLT hash and description. Simultaneous actions, branch and intermediate locations, individual phase impedances and other phase combinations require OneLiner. For a manual event use **Fault connection**, impedance and **Pre-fault network condition**. [ASPEN v15 Appendix I.2, FLT fields and codes](https://www1.aspeninc.com/man/1lv15/i2faultspecificationfileformat.htm)

### ADX, CHF and ADR — attachments

ADX and CHF carry changes to an existing case. Provide the correct base and select changes in application order. Applying them in AEGLab requires the native OneLiner worker. An `.adr` can be retained and fingerprinted. Its engineering role is unresolved in this implementation and its presence blocks a case-set solve. Identify the producing tool and revision before relying on that attachment. [ASPEN change-file workflow](https://www.aspeninc.com/post/how-to-keep-oneliner-base-case) · [ASPEN ADX role](https://www.aspeninc.com/software-module/cim-module)

## GE PSLF

### EPC — static network

Open a supported, complete counted `.epc` to inspect its electrical records and solve an eligible fixed-control AC case through pandapower. The replay keeps specified controls at their saved settings. For eligible edits **Save As** can write a derived EPC, reopen it and verify the operating point. Compare source bus voltages, terminal flows, taps and ratings when qualifying a new case. [Validated EPC layouts and replay assumptions](https://github.com/AmirExir/portfolio/blob/main/GNN/PSLF_CASES.md)

### DYD and EPCL — native dynamics

A PSLF `.dyd` supplies dynamic models. A user-written model or automation procedure may also use EPCL, including `.p` source. The AEGLab EPC adapter covers steady state. Run DYD and EPCL workflows in the corresponding PSLF environment. [Southern California Edison model submission example, p. 18](https://www.sce.com/sites/default/files/custom-files/PDF_Files/ELECTRIC_FORM_14-918_PDF%20fillable_11.15.2023.pdf#page=18)

## PowerWorld

### PWB and PWD — electrical case and drawing

`.pwb` is the native electrical case. **Project → Vendor cases** can inspect recognized PWB files. The included June 2016 example has a separately verified saved-state replay. Other binaries need a qualified conversion for AC results. A licensed Windows SimAuto export route can create PTI33 RAW for the eligible steady-state importer. A `.pwd` carries a PowerWorld display layout. AEGLab draws its own one-line from the electrical case. [PowerWorld case and display files](https://www.powerworld.com/knowledge-base/what-is-the-difference-between-the-pwb-and-pwd-files-used-by-simulator-and-what-are-powerworld-project-files)

### AUX — data, contingencies or automation

An `.aux` may contain a network, partial data, contingency definitions, transient events, settings or commands. The content matters. AEGLab's vendor inspector reads supported full network exports. Its editable power-flow path qualifies the fingerprinted February 2018 ACTIVSg2000 AUX example. For other networks, export a supported RAW and validate its conversion. Native PowerWorld AUX scripts and transient/contingency definitions belong in Simulator. In AEGLab, specify independent outages with its supported CON or equipment-ID CSV. [PowerWorld contingency exports](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Contingencies_Tab.htm) · [PowerWorld transient data formats](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Transient_Stability_Data_GEDYD.htm) · [AEGLab replay evidence](https://github.com/AmirExir/portfolio/blob/main/GNN/POWERWORLD_CASES.md)
