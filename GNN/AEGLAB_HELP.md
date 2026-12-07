# AEGLab user guide

## Start here

Advanced Engineering Graph Lab (AEGLab) combines a network editor, graph neural network screening and electrical studies. The opening one-line shows a solved 320-bus Oberrhein feeder. To use your own power-flow case, choose **Steady state → Open study files**. Select the primary network file under **Open a case file** and choose **Open uploaded case**. Use the local Mac launcher for private cases. Browser uploads are processed on the selected server.

If you know the producing software, open **Project → Vendor cases** and choose **PSS®E**, **PSCAD**, **GE PSLF**, **PowerWorld** or **ASPEN OneLiner**. For instructions on an extension, use the vendor's topic in this Help menu.

| What do you want to calculate? | Engine available through AEGLab | Input to start with |
| --- | --- | --- |
| Balanced steady-state bus voltages and branch flows | Included pandapower Newton–Raphson solver on CPU | Supported AC network case |
| Independent N−1 outages | Same AC solver, with an intact base and a separate solution per outage | Same network, plus selected equipment or a supported CON/CSV |
| Electromechanical dynamics | Optional open-source ANDES on CPU. The hosted example includes recorded results. | Matched supported PSS®E RAW and DYR, then a fault bus and duration |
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

## Contingencies

Choose **Open study files** for the AC base and its outage set. **Selected equipment** builds a study from the open case. **Contingency file** reads named events. **All circuits** offers an interactive sweep on eligible case sizes. Check the pre- and post-contingency voltage bands and rating period in **Study criteria**.

### CON and CSV definitions

A supported `.con` can list several named outages. Each `CONTINGENCY` block contains one `OPEN BRANCH FROM BUS … TO BUS … CKT …` action and a closing `END`. The two bus numbers and circuit ID must identify exactly one source branch. The dialog provides matching three-bus RAW and CON examples. For a case without original circuit IDs, use the two CSV columns `contingency,equipment_id`. **Download outage CSV example for this case** supplies IDs from the current model.

Select the events, then **Run selected contingencies**. Open an individual outage on the one-line or in its detailed results. A failed solve or an unsupplied bus needs separate review. The PSS®E section explains SUB, MON, DFX and ACC and the difference between a static outage and a timed dynamic event.

## Dynamics

**Dynamics → Open study files** takes the original RAW network and its matching DYR machine/control models. Select **Current PSS®E model files**, the faulted bus and the clearing duration. A configured ANDES installation enables **Run uploaded dynamic study** for validated PTI 32/33 cases up to 150 buses using the supported GENCLS, GENROU, EXDC2 and TGOV1 models. Open the matching edited source if the operating point has changed.

The implemented event is a balanced three-phase fault applied at 1 s and cleared to the original intact network. The run calculates a 12 s trajectory and analyzes the intact equilibrium. Select bus voltage, bus angle, rotor angle or rotor speed to view available channels. The **Recorded three-bus result** is offered for its exact example inputs and event settings. A fresh run is labeled **Live dynamic result**. See the PSS®E topic for timed scripts and user-written models. [ANDES input formats](https://docs.andes.app/en/stable/tutorials/05-data-and-formats.html)

## EMT

### Linear RLC circuit

Choose **Linear RLC circuit** and open a supported `.cir` or `.net`, or use the example. Click **Run free EMT** to calculate instantaneous node voltage in V and element current in A. The engine takes the netlist's resistors, inductors, capacitors, independent sources, timestep and stop time. It compares two timestep resolutions and exports waveform CSV and a study report. This route requires no PSCAD installation. [Netlist syntax, supported components and analytical check](https://github.com/AmirExir/portfolio/blob/main/GNN/FREE_EMT.md)

### PSCAD project or channels

Select this option for an existing PSCAD project or simulation output. Opening a schematic reads its stored drawing. Opening recorded channels plots a previous run. Native execution builds and runs a registered case with its dependencies on a configured Windows installation. Choose the **PSCAD** help topic for file roles and the license distinction.

## Short circuit

Choose **Open study files** for a full ASPEN OLX or a native OneLiner OLR case. To try the included solver immediately, select the example, bus 102, a three-phase fault, 1 pu prefault voltage and zero fault impedance. **Run short circuit** gives about **1.6652 kA RMS per phase** for this specific 115 kV teaching case. The study exports per-phase phasors and a report.

The included solver builds sequence networks from supported lines and synchronous machines with explicit impedances. It solves three-phase, B–C, A-to-ground and B–C-to-ground bus faults. Ground faults also require the return path and zero-sequence data. You specify the positive-sequence prefault voltage magnitude at the faulted bus. Relay coordination, breaker duty and a general PSS®E SEQ import are outside this workflow. [Model assumptions and independent OpenDSS check](https://github.com/AmirExir/portfolio/blob/main/GNN/ASPEN_CASES.md)

## Graph learning

Choose **Working case** for an eligible intact feeder. Select the target and device, enable AC verification and run. Open the prediction on the one-line to see GNN estimates alongside the AC quantities. A seeded **Feeder dispatch** or **Transmission voltage/thermal** study uses its own sampled operating point. Select **Show screened network** for that dispatch. The seed and scenario index reproduce the draw for the same case and study profile.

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

An `.idv` is a PSS®E response file and `.py` can drive PSS®E through Python APIs. The commands determine whether the file edits a network, applies and clears a timed fault, trips equipment or performs another operation. For example, PNNL’s DCAT manual assigns the initiating event to an IDV input and saves the resulting channel values in an OUT file. AEGLab's dynamics adapter takes explicit event settings in the GUI. IDV and Python event-script upload or execution are unsupported. [PNNL DCAT 2.0 manual, p. 59, ControlFiles](https://www.osti.gov/servlets/purl/1569643#page=68) · [Siemens PSS®E automation course, §2.6](https://assets.ctfassets.net/17si5cpawjzf/42jk5bc1nJANhGqn1DJJGH/d2ab4fc952aef63f515a8fe6728321ef/SIE-GSW-U-PTI-PSS-E-Course-Catalog-EN-2025.pdf#page=11)

### SEQ, OUT and OUTX — fault inputs and dynamic outputs

A PSS®E `.seq` supplies sequence data for fault analysis. AEGLab can identify the attachment. Its portable short-circuit solver reads the required data from a supported ASPEN OLX. A native PSS®E `.out` or `.outx` holds dynamic channel output in a vendor binary format. Read those channels with compatible PSS®E tools. AEGLab exports its own dynamic channels to CSV. The PSCAD reader expects a different, ASCII OUT format paired with INF. [PSS®E sequence-file role](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Fault_Analysis_Dialog.htm) · [Siemens training, channel and snapshot formats, p. 15](https://descargas.indielec.com/Sesion_3_formacion_PSS.pdf#page=15)

## PSCAD

### PSCX, PSLX and PSWX — projects, libraries and workspaces

Open a `.pscx` case project or a `.pslx` library to inspect stored schematics and component parameters. Edit supported numeric literals and use **Save As** to write a checked native copy. A `.pswx` workspace refers to case/library projects by name. Attach the corresponding member files to open them. External source, library and object attachments can be inventoried. Their behavior depends on the original components and build environment. [PSCAD workspace and project organization](https://www.pscad.com/webhelp/PSCAD/The_Application_Environment/The_Workspace/The_Projects_Section.htm)

### INF, OUT and PSOUT — EMT results

Select the `.inf` channel index and all matching numbered ASCII `.out` blocks for one run to plot and export its time series. For binary `.psout`, export the channels to PSCAD ASCII first. Loading output files displays the existing calculation. [PSCAD EMTDC output formats](https://www.pscad.com/webhelp-v502-ol/PSCAD/Features_and_Operations/EMTDC_Output_Files.htm)

### Why native execution needs PSCAD

A project can call master-library components, custom controls and compiled models. PSCAD builds the project for EMTDC using a compatible Fortran compiler. AEGLab's Windows bridge calls PSCAD through its Automation Library for a registered, matching project. That requires an automation-capable licensed installation. The v5.1 Free Edition has size limits and excludes the Python Automation UI/Library. A compatible free GFortran compiler is available. AEGLab's independent linear RLC engine uses its own netlist and equations. Native Windows execution still needs project-specific validation. [PSCAD editions, §§3.2–3.3](https://www.pscad.com/knowledge-base/download/Getting%20Started%20PSCAD%20v5-1-0.pdf#page=5) · [Vendor compiler requirements](https://www.pscad.com/knowledge-base/article/743)

## ASPEN OneLiner

### OLX and OLR — fault study base

`.olx` is an XML export. **Short circuit** reads supported full v15 networks with the required sequence data. The vendor inspector can list additional record classes beyond those the fault engine solves. A binary `.olr` needs the optional licensed Windows OneLiner v15.8+ v15-series worker for native reading and fault calculation, or a full OLX export from OneLiner for the portable route. Native Windows qualification remains an installation-specific step. [ASPEN v15 file definitions, §11.1](https://www1.aspeninc.com/man/1lv15/111olxandadxdatafiles.htm)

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
