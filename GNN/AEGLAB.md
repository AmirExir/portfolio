# AEGLab network studies

AEGLab is the interactive engineering workspace in the Power Grid GNN Streamlit app. The selected network, service edits, displayed study, diagram and result tables share one session. The AC and dynamic engines calculate the electrical quantities shown here. The **GNN screen** command predicts bus voltage or branch loading for a supported intact feeder and can verify the current dispatch against an independent AC solve. [Open AEGLab](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab)

**Help** in the toolbar opens the [study and file guide](AEGLAB_HELP.md), organized by analysis and source software. On Windows x64 use **Set up AEGLab.cmd** once, then **Open AEGLab Desktop.cmd** or **Open AEGLab Browser.cmd**. On macOS start **Open AEGLab Desktop.command** for the native window. Both interfaces use the shared case editor, electrical engines and GNN checkpoints. [Native desktop guide](AEGLAB_DESKTOP.md)

## Open, edit and save a file

- **Steady state → Open study files → Browse files → Open uploaded case** reads the selected file on this instance. For controlled cases use the Mac launcher. To try the workflow immediately, open the [three-bus teaching case](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab?case=raw3) or download **Example RAW file** from the Open menu.
- **Steady state → Network data** opens the inventory. Double-click a row or a symbol on the one-line to inspect the original record and edit supported working properties. A load accepts MW/Mvar or MW and power factor. A regulated generator can expose MW, voltage target and capability bounds. Use **Apply changes**, then **Run AC power flow** to solve the working case on the CPU. View bus voltages and branch loadings under **Steady state → AC results**.
- **Save As → File format → Prepare file → Download working copy** writes a new file. AEGLab working cases save the original upload or a fingerprinted library reference together with setpoints, switching edits and criteria. Reopen an `.aegcase` through **Steady state → Open study files**. A RAW copy patches eligible input fields in the original records and keeps the source solution columns. The supported PSLF EPC export solves and verifies a fixed-control snapshot, updating saved bus states, online generator injections and regulating-bus voltage targets for eligible setpoint edits. Verification reopens the text in AEGLab and repeats AC power flow. Unsupported native edits can be retained in an AEGLab working case.
- **PSS®E RAW v34/v35 and RAWX v35** open in a source-inventory view. Select **Edit loads** to change the constant-power PL (MW) or QL (Mvar) of a particular bus and load ID. **Save As → Prepare native file → Download working copy** writes an edited copy and reopens the source records to verify the edits. Other fields, including saved solution data, retain their source values. Run the derived file in PSS®E for a new solution. These revisions also accept gzip input within the 8 MiB limit.
- Opening a PSCAD `.pscx` or `.pslx` switches to its project explorer. Choose the schematic, component and numeric parameter, edit the magnitude and apply it. The drawing uses recorded component origins and wire vertices. **Save As → Prepare native file → Download project copy** uses MHI's XML writer and reopens the file to check instance IDs and edited fields. The unit and dependent-file references remain part of the project. A native case copy has a corresponding new namespace. Library file copies retain their internal namespace. Compiling the derived case and validating its dynamic behavior requires the project's libraries and a licensed PSCAD host. [MHI project file API](https://www.pscad.com/webhelp-automation-library-v1.0.2/xml/pscad/project.html)
- **GNN screen** identifies compatibility and available devices. On intact CIGRE MV and Oberrhein, choose the voltage or thermal checkpoint and optionally compare against AC at the same working setpoints. The displayed device is for learned inference. The numerical AC and N−1 solver uses pandapower on the CPU. [Models and benchmarks](AC_BENCHMARK.md)

## Model files and study engines

A new session opens the solved 320-bus Oberrhein distribution network. Its voltage and thermal GNN checkpoints can screen the same intact working case under **Graph learning → Screen a network**. Explicit case and bus links open their requested model and location. Choose another public case from **Steady state → Open study files**. A direct link to a public case with up to 64 buses solves its intact base on first entry. Uploaded AC cases wait for **Run AC power flow**. The header identifies the displayed study, minimum and maximum voltage, number of rated circuits and maximum assessed thermal loading.

Choose **Open study files** in Steady state, Contingencies, Dynamics, EMT or Short circuit. The general **Open case** action also accepts supported vendor documents. Select the primary file under **Open a case file**, its related files under **Companion models and libraries**, then **Open uploaded case**. **Model files** lists each original name, size, role and SHA-256 and exports a manifest. Each selection can contain up to 32 files and 32 MiB total. The text model readers accept up to 8 MiB per source. ASPEN has a separate 16-file limit.

| Inputs | Available study |
| --- | --- |
| AC case + named outage file (CON or CSV) | Open the case and definitions together under **Contingencies → Open study files**. Select named outages, run an independent AC solution for each, then open the selected result on the one-line or in the voltage and branch tables. |
| PSS®E RAW + DYR, optional IDV or numeric psspy event | Inspect the bus, model and identifier for each recognized declaration. Run a supported source-matched pair through ANDES under **Dynamics → Current PSS®E model files → Run uploaded dynamic study** when the ANDES environment is installed. |
| PSS®E RAW or SAV + DYR + DLL | Inspect PE machine type and file hashes. A private PSS®E 35 worker can check that the installed case, ordered DLLs and dynamics file load together. Its JSON identifies this operation as a load check. An uploaded executable supplies identity metadata only. SNP and SEQ can be identified with the case. |
| PSCAD PSWX, PSCX, PSLX | See the workspace's declared projects and simulation sets, attach projects and libraries by original name and namespace, and open individual schematics. Native PSCAD execution uses a registered project and its matching libraries. INF plus OUT files plot recorded channels. Binary PSOUT needs ASCII export. External source, object and library attachments are inventoried by name and hash and require native build validation. [PSCAD external component resources](https://www.pscad.com/knowledge-base/article/934) |
| ASPEN OLX with optional v15 FLT, or a native base with ordered ADX/CHF or ADR | The portable sequence engine calculates faults for supported full OLX models. Applying changes or solving a binary OLR requires the registered Windows OlxAPI runtime. ADR can be retained and identified. An unresolved ADR prevents a case-set solve. [Fault studies and verification](ASPEN_CASES.md) |
| Circuit netlist CIR or NET | Run an independent CPU electromagnetic-transient study in **EMT → Linear RLC circuit**, or open the file directly. Download instantaneous V and A waveforms, the timestep comparison and the source-fingerprinted study report. [Free EMT input format and analytical test](FREE_EMT.md) |

**Model files → Attach or replace companion files** can replace or remove the companions while retaining the primary file. An edited PSCAD member must remain attached with identical original bytes. Native PSS®E load checks and ANDES runs use original case files. Save and reopen the edited base with matching dynamics to include working changes.

For PSCAD, the selected registered project declares its own library load order. A full workspace must supply matching copies of that project's required libraries. Other libraries declared by the workspace can belong to its other projects. A standalone project with no attached libraries can use operator-installed libraries. The run rechecks the staged source, manifest and ordered library hashes. Attached external compiler or model assets require native-host validation and can be inventoried without running the project.

For a private PSS®E load check, set `AEGLAB_PSSE_PYTHON` to a Windows interpreter that imports the licensed `psse35` and `psspy`. Set `AEGLAB_PSSE_PROJECTS` to the operator-managed project directory. Each project has a `study.json` beside its installed originals, with `base`, `dynamics`, ordered `libraries`, `version` (exact installed 35.x.y), `bus_capacity` and `sha256` (one filename-to-digest entry for every input). The worker verifies the installed bytes and calls the native API on temporary copies. Host acceptance still requires a successful load with the actual licensed build and compatible user-model binaries. [Native load adapter](aeg_psse_native.py)

## First study

**Steady state → Interconnection** opens the large-load planning study. Select a source bus, enter MW and power factor, supply hourly demand and choose independent outages. Compare the same working network with and without the project, inspect an hour on the one-line or available geographic atlas, and compare load flexibility, storage discharge and a hypothetical rating increase. The desktop has the same study under **Study → Interconnection planning**. [Teaching-case walkthrough and input format](AEGLAB_HELP.md#interconnection)

On the original synthetic Texas case, choose **Fixed generation** or **Share MW by headroom**. The second option schedules online generators within their declared active-power ranges before each solve. Verify the same sampled hours under both scenarios and compare the source limits, coverage and voltage alerts. [Dispatch assumptions and matched audit results](AEGLAB_HELP.md#interconnection)

The geographic view uses the open case's bus IDs and coordinates. A gold marker locates the project, purple rings identify GNN voltage alerts, and the AC solution supplies the bus voltages and circuit loading. The browser can focus the map on the project and its connected circuits. The separate North American Public Grid Atlas provides regional reference geography. [Open the interconnection teaching case](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab?case=raw3&study=interconnection) · [Public Grid Atlas](https://amirexirpe.com/grid-atlas.html)

1. From the top toolbar choose **Open study files → Network model → IEEE RTS 24-bus → Open library case**. This example has continuous circuit ratings. Select **Steady state → Network data** to search buses, branches, loads, generators and shunts. Select a row and **Open on diagram**. In **Steady state → One-line / atlas**, choose **Grow one hop**, **Add to view**, **Previous view** or **Whole case**. Open equipment stays available for inspection. ACTIVSg2000 also has a geographic atlas with synthetic station locations. [Geographic sources](NETWORK_GEOGRAPHY.md)
2. Click **Run AC power flow**. Under **Steady state → AC results** inspect the applied criteria, number of assessed elements, source limit warnings, voltages, terminal MW/Mvar and circuit loading. The RTS example with the default settings produces six low buses and one high bus out of 24, with zero overloads among 38 assessed circuits.
3. Under **Contingencies → Selected equipment**, choose `line:2` and **Run selected contingencies**. Select the new study on the diagram. The default RTS example assesses 37 circuits in that outage. Each selected element gets its own solve from the working base. Under **Steady state → Network data**, **Take out of service** and **Place in service** edit the working base itself. A service or criteria change invalidates earlier results.
4. Blue buses are below the selected voltage band, red buses above it and orange circuits above the thermal threshold. Switch **MW**, **Mvar**, **Thermal %** and **Voltage %** independently above the drawing. AC meter labels stay on screen. Choose **From bus**, **To bus** or **Both ends** for signed terminal power. A positive value enters the circuit at that source terminal. Switch on **Device P/Q** for solved generator, reference, load and shunt injections. Device power is positive into the bus and negative for demand. The one-line places each reading on its device symbol. The atlas groups individual device readings at their bus. Voltage is a percentage of nominal bus voltage. Thermal loading uses the continuous or emergency rating applied to that study. An unqualified rating has no percentage. **Bus numbers** controls the IDs independently. The schematic preserves parallel circuit IDs. The atlas connects known terminal locations when route geometry is unavailable.
5. Download each results table as CSV or download all retained studies as JSON. Under **Project → Model files**, **Save or reopen a working scenario** exports a small JSON with edits, criteria and the source SHA-256. To restore it, load the identical original and choose **Replace working scenario**. Run the solver again after restoration.

**Project → Assistant** runs the same working-case commands as the buttons. It uses a local command parser. Try `show bus 10`, `grow`, `open line:3`, `undo edit`, `run power flow`, `which buses have low voltage?`, `run contingency on line:2` or `show overloads`. A bus view and a bus outage are different actions. Use `open bus view 10` to inspect and `take bus 10 out of service` to switch. Enter an exact source ID when several circuits share terminals. Each reply identifies the selected case or study when reporting engineering results.

For networks with up to 100 circuits, open **Contingencies → All circuits** or type `run all circuit outages` in the assistant. Each in-service line and transformer is opened independently. Export the full summary or select an outage for detailed inspection. A rerun on RTS-24 with default screening criteria attempted all 38 circuits. Thirty-six converged with full supply, one left a bus unsupplied, and one did not converge. Three outages produced thermal overloads. The highest assessed loading was 101.42% of the continuous rating. The intact base also had six source P/Q limit violations reported by the solver. For larger networks, use **Contingencies → Selected equipment** to study a selected set of outages.

### Named contingency inputs

A UTF-8 CSV uses the columns `contingency,equipment_id`. Copy exact source IDs from Network data or download the case-specific CSV example under **Contingencies → Contingency file**. For cases carrying original circuit identifiers, a text CON file can specify one branch outage per named event using the following syntax. The two endpoint buses can be written in either order. A circuit ID distinguishes parallel branches. [Example of PSS®E contingency syntax, Appendix A](https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-24843.pdf#page=192)

```text
CONTINGENCY 'West to East A'
OPEN BRANCH FROM BUS 101 TO BUS 205 CKT A
END
```

The reader validates every definition against the active case before accepting the file. A multi-element event, an unknown circuit, or an unsupported instruction produces an error. File-based reports retain the source filename, source and case hashes, event label and exact equipment ID. Power-flow results include the applied rating basis, voltage bands, unsupplied buses and convergence status.

## Inputs, assumptions and scale

| Source | Available workflow |
| --- | --- |
| IEEE 14, RTS-24, IEEE 118, synthetic Texas ACTIVSg2000, CIGRE MV, Oberrhein and PEGASE 9241 | Editable balanced AC cases. The case notes identify source numbering, voltage control assumptions, geographic coordinates and ratings. IEEE 14, IEEE 118 and PEGASE have no qualified thermal limits in this workflow. |
| MATPOWER literal v2 `.m` | Load a static case containing supported bus, generator and branch arrays. Circuit and generator keys use source row IDs. MATPOWER lacks a frequency field, and this import uses 60 Hz. Electrical inputs outside the supported conversion stop the import. |
| PSS®E PTI v32/v33 `.raw` | Load the supported static subset with its original source buses and circuit IDs. Native SAV, DLLs and other device/control classes require the appropriate vendor workflow. |
| PSS®E revision 34/35 `.raw`, revision 35 `.rawx` | Source bus and circuit topology, named load PL/QL edits and native copy export. The numerical AC adaptor applies to the supported PTI32/33 subset. |
| GE PSLF `.epc` | Eligible full cases load after device checks and reproduction of the recorded bus state at the fixed source controls. The Case workbench provides additional inspection. [PSLF scope](PSLF_CASES.md) |
| PowerWorld `.aux` | The archived February 2018 ACTIVSg2000 AUX loads into the editor after the source hash, bus voltages and terminal flows match. The working case identifies all 544 units, 1,350 loads, 157 shunts and 3,206 circuits. Other supported AUX inputs open in Case workbench for inspection. [PowerWorld study](POWERWORLD_CASES.md) |
| PowerWorld `.pwb`, ASPEN `.olx` | Case workbench provides inventory and saved-state PWB replay. AEGLab calculates bus faults on supported full OLX models. Native OLR and ordered ADX/CHF changes use the licensed Windows OneLiner worker. [Vendor import matrix](CASE_FORMATS.md) |
| Positive-sequence models and PSCAD channels | **Dynamics** accepts supported RAW/DYR pairs. **EMT** opens circuits, PSCAD projects and recorded channels. |

The editable inventory covers buses, two-terminal lines, two-winding transformers, equivalent impedances, loads, regulated and fixed-power generation, external references, shunts and supported switches when present in the source. Built-in feeders expose their original controllable switches. Balanced AC results describe the positive-sequence equivalent. Three-phase unbalance, protection coordination, automatically operating native controls, proprietary dynamic libraries and switching-level EMT require their respective models and engines. The separate IEEE 13-node benchmark exercises an unbalanced feeder. [Unbalanced feeder results](UNBALANCED_FEEDER.md)

Pandapower 3.2.1 runs Newton–Raphson AC power flow. Study outputs identify the source, settings, edits, outage, limits and solver version. Default bands are 0.95–1.05 pu pre-contingency and 0.90–1.05 pu post-contingency at buses above 0 kV. These are editable screening settings. For the applicable ERCOT voltage scope set the nominal kV filter and review the event and facility criteria. Continuous and available emergency ratings are separate selections. AC uses the larger terminal MVA on source-MVA-rated circuits. Native feeder lines use ampacity and feeder transformers use their specified current loading basis. Missing qualified ratings remain unassessed. [Criteria and scope](ERCOT_CRITERIA.md)

On one local single-threaded check of the public 9,241-bus PEGASE equivalent, the intact solver and report took 1.08 s. The `line:0` outage took 1.35 s. Both converged with all 9,241 buses supplied. The drawing includes 16,049 circuits. The published equivalent fixes certain line-end shunts as nodal shunts. Its outage results therefore reflect that representation. These timings concern the steady-state engine and exclude browser rendering, file ingestion and GNN training. [PEGASE case description](https://matpower.org/docs/ref/matpower6.0/case9241pegase.html)

## Local launch

From the repository root use the existing app environment or install the pinned GNN requirements. Browser uploads are processed on the chosen Streamlit server. Run locally for controlled cases.

The hosted environment pins SciPy 1.16.3 for the sparse AC and DC calculations. The graph learning pages use PyTorch and PyTorch Geometric.

On a Mac with the app environment installed in `.venv`, double-click **Open AEGLab.command** in the GNN folder. It starts its search at port 8540 and opens a current instance for this checkout or starts a fresh one on an available port. Existing study sessions stay open. Terminal prints the address it chose. The launcher works with VS Code closed and uses the optional `.venv-andes` environment if installed. Set `AEGLAB_PORT` to change the starting port. [Mac launcher](Open%20AEGLab.command)

```sh
python -m pip install -r GNN/requirements.txt
GNN_ENABLE_CASE_UPLOAD=1 python -m streamlit run GNN/app_streamlit_gnn_powergrid.py --server.address=127.0.0.1
```

The application opens on AEGLab. The same workspace is available at `/AEGLab` on the printed local URL. Editable text cases accept gzip compression. Both the uploaded file and the decompressed case are limited to 8 MiB. The vendor inspection workbench accepts files up to 32 MiB on a private instance. All edits apply to a session copy.

### Verify a public deployment

Community Cloud runs `GNN/app_streamlit_gnn_powergrid.py` with the versions in `GNN/requirements.txt`. Streamlit 1.68.0 includes fixes for sessions importing Python modules during an update and for sessions opened after that update. The Arrow pin matches the version the deployment service selected for this app. [Streamlit’s concurrent import fix](https://github.com/streamlit/streamlit/pull/17985) · [New-session reload fix](https://github.com/streamlit/streamlit/pull/17981)

Study bookmarks such as `/Transmission_screen` open their study inside AEGLab, including on the first visit after a restart. The router registers the original page scripts so a bookmark and an in-app page switch resolve to the same study. Running one of those scripts directly with `streamlit run` opens its standalone interface.

After publishing, open `/AEGLab?case=raw3` in a new browser session. Click **Run AC power flow** and open **AC results**. With the unedited three-bus teaching case, pandapower converges to **1.020 pu at bus 101**, **1.010 pu at bus 205**, and **0.997 pu at bus 330** (rounded). If the public page reports a startup error, **Manage app** shows the dependency and worker logs for that deployment. A reboot starts a fresh worker and interrupts active web sessions. [Community Cloud recovery instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app)

## Stability and EMT

**Dynamics → Kundur two-area benchmark** displays a checksum-verified, previously executed 2,888-sample ANDES record from the ten-bus benchmark. With the optional ANDES environment, **Run Kundur fault and eigenanalysis** executes a fresh 1/120 s requested-step simulation. Each display identifies the source, event, samples and solver. Download bus voltage trajectories, recovery timings and modal damping. [Benchmark and assumptions](DYNAMICS.md)

**Dynamics → Current PSS®E model files** runs a matched static and dynamic pair up to 150 buses. The adapter checks the base, machine IDs and model inventory. Supported models are GENROU or GENCLS, EXDC2 and TGOV1. Embedded event records and user-written models require a different workflow. Select the source fault bus and a duration from 0.01 to 0.50 s. Enter the fault application and run end times, or read the supported single-fault IDV sequence or its five-call numeric psspy equivalent. The default begins at 1 s and ends the simulation at 12 s. Results include voltage trajectories and an eigenanalysis of the intact operating point. Events in these studies have no assigned NERC contingency category. Workspace switching edits apply only to the steady-state study. For dynamics, provide the corresponding initialized RAW and DYR.

The **Three-bus RAW and DYR example** displays a recorded result even on hosts without ANDES. The view matches both source checksums and event settings before offering it. **Output quantity** switches among bus voltage (pu), bus angle (electrical degrees), machine rotor angle (electrical degrees) and machine speed (pu). The shaded region marks the fault interval. **Channel readings** lists each selected channel's first, minimum, maximum and final sample. Fresh runs of either dynamic study export these state channels. The earlier saved Kundur trace contains bus voltages.

The uploaded dynamic study uses the frequency from the RAW header. Both P and Q of the dynamic loads use constant impedance after initialization. The default fault has zero resistance and 0.0001 pu reactance. An imported supported IDV or numeric psspy event can specify the fault impedance on the study system base. EXDC2 requires Switch=0 in this adapter. The output includes intact swing MW/Mvar, declared bounds, dynamic load fractions and mutually exclusive pole counts.

To reproduce a file-based run, download **Example RAW file** and **Example dynamics file** from **Dynamics → Open study files**. Select the RAW as primary and the DYR as its companion. Both classical machines have illustrative inertia H = 4 seconds and damping D = 0, with the original generator IDs G1 and G2. Select bus 330, set the duration to 0.10 s and run the uploaded study on a configured ANDES installation. ANDES 2.0.0 initialized and converged through 12 seconds, producing 1,447 voltage samples. Bus 330 reached 0.000553 pu during the fault and 0.996970 pu at the final sample. These parameters describe an authored teaching case. [Case](demo/psse/three_bus.raw) · [Machine models](demo/psse/three_bus.dyr)

Set up the ANDES environment once, then launch Streamlit using the app environment.

```sh
python3.12 -m venv .venv-andes
.venv-andes/bin/python -m pip install -r GNN/requirements-dynamics.txt
.venv-andes/bin/andes prepare --nomp --pycode-path .venv-andes/pycode
AEGLAB_ANDES_PYTHON="$PWD/.venv-andes/bin/python" AEGLAB_ANDES_PYCODE="$PWD/.venv-andes/pycode" GNN_ENABLE_CASE_UPLOAD=1 \
  python -m streamlit run GNN/app_streamlit_gnn_powergrid.py --server.address=127.0.0.1
```

An existing trusted generated-code directory can be selected using `AEGLAB_ANDES_PYCODE`. The app runs each dynamic job in an independent temporary directory with a four-minute timeout.

The 150-bus limit applies to the interactive workflow. The [offline dynamics experiment](DYNAMICS_SCALING.md) separates time-domain simulation from eigenanalysis and documents its narrower inputs, resource limits and validation scope.

**EMT → PSCAD project or channels** accepts one channel-index INF and all numbered ASCII OUT files from a single run, up to 32 MiB total. The reader validates channel counts, sample times and finite values across blocks. It plots channels with source units and exports CSV plus a JSON index with file hashes. For PSOUT use the vendor ASCII export. [PSCAD EMTDC output formats](https://www.pscad.com/webhelp-v5-ol/PSCAD/Features_and_Operations/EMTDC_Output_Files.htm)

**EMT execution** in an open PSCX project offers the configured native study when the original case matches the operator-installed source. It stages numeric component edits in a temporary project copy, keeps the installed dependencies and returns the run output and source fingerprints. The integration is exercised with an automation test double. A native Windows run with the relevant compiler, libraries and license remains a qualification step.

**Native PSCAD execution** requires a private Windows host with PSCAD V5, a licensed compiler/runtime and the compatible MHI Automation Library. Set `AEGLAB_PSCAD_PROJECTS` to an operator-managed directory. Each immediate child represents one trusted, self-contained project and includes a `study.json` such as the following:

```json
{"project":"example.pscx","libraries":["controls.pslx"],"output_stem":"signals","end_time_s":1.0}
```

The example identifies input and output names for an existing project. Configure the actual project to save single-run ASCII channels with the specified output stem and a final output sample at the expected time. Keep inputs and relative library resources inside the project directory and reserve the output stem for generated channel files. Set optional `project_name` or `pscad_version` if needed. The adapter copies the bundle, starts a new PSCAD session, checks reported load/build errors, and verifies fresh output files and their end time before showing results. The study assistant also accepts `run PSCAD project <configured name>`. A licensed end-to-end Windows acceptance run is outstanding. Mac and public deployments can inspect completed EMT channels. [PSCAD launch API](https://www.pscad.com/webhelp-v502-al/reference/launching.html) · [PSCAD project automation](https://www.pscad.com/webhelp-v502-al/reference/project.html)

## Short-circuit and circuit EMT outputs

**Short circuit → Run short circuit** opens the results for the displayed bus and fault connection on the named OLX teaching system. Choose the faulted bus and connection before running. Results include a phase-current phasor plot (RMS kA and electrical degrees), a numerical current table and CSV/JSON exports. **Open study files** selects an independent OLX or OLR model and ordered changes. The fault engine requires the relevant sequence data for the selected fault. [Portable solver scope and native Aspen workflow](ASPEN_CASES.md)

**EMT → Linear RLC circuit** shows circuit connectivity before the solve. Each two-terminal component connects its positive and negative netlist nodes. Switch to the netlist to see source values and the simulation step. **Run free EMT** calculates instantaneous circuit voltages and branch currents with the built-in CPU engine and exposes the waveform CSV, timestep comparison and study JSON. Native PSCAD projects use their original schematic and registered PSCAD host. [Circuit solver, units and validation](FREE_EMT.md)

## Relationship to AELab

AEGLab maintains the editable network, numerical studies and graph-learning models. The separate AELab application automates engineering tasks in vendor environments. Keeping the Python environments and release cycles separate lets either tool be tested with its own dependencies. A future integration could launch AEGLab from AELab and exchange a versioned study manifest containing source hashes, original equipment IDs, event definitions, units and solver versions. That integration is a proposed next step.

## Verification

```sh
python -m unittest GNN.tests.test_aeg_case GNN.tests.test_aeg_studies GNN.tests.test_aeg_sweep GNN.tests.test_aeg_workbench GNN.tests.test_aeg_study_desk GNN.tests.test_aeg_specialist GNN.tests.test_aeg_dynamic_inputs -v
```

The tests cover case imports and original IDs, independent steady-state solves, unsupplied buses, parallel circuits, missing ratings, reversible edits, changing criteria, invalidation of old results, output files, commands and GUI navigation. The larger PEGASE check exercises the public case loader and AC runner. The PSCAD adapter test uses an automation test double to exercise build failures, stale outputs and incomplete traces. It does not establish native software equivalence or production qualification.

## Interface references

| Reference | Workflow used in AEGLab |
| --- | --- |
| [SPP inverter-based generation integration study, Figure 10.3.1, p. 126](https://www.spp.org/documents/64834/20190828%20-%20spp%202019%20inverter%20based%20generation%20integration%20study.pdf#page=126) | PSS®E draws a network from a selected bus and grows it by a chosen number of levels. AEGLab pairs the searchable network table with a drawing, a local bus view and one-hop growth. |
| [PowerGEM TARA Studio and Viewer](https://power-gem.co/software/tara-software/) | TARA puts case inspection and solving beside graphical and tabular contingency analysis. AEGLab keeps the working base, outage definitions, solve status, unsupplied buses and rated overload results together. |
| [PSCAD Projects workspace](https://www.pscad.com/webhelp/PSCAD/The_Application_Environment/The_Workspace/The_Projects_Section.htm) and [graph frames](https://pscad.com/webhelp-v502-ol/PSCAD/Online_Plotting_and_Control/Graph_Frames.htm) | PSCAD organizes a project together with its dependencies and plots output channels. AEGLab's EMT desk groups source files, the chosen engine and voltage/current waveforms. |

### Rehearse the feeder demonstration

1. Open [the Network desk](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab). Select a bus and open its local one-line. Grow the drawing to include its neighbors.
2. Open [the feeder dispatch](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab?study=feeder). Keep the Oberrhein thermal checkpoint, seed 1803, scenario 195 and AC verification. Select **Run feeder screen**. This is an independent high-demand operating point from the checkpoint's test split.
3. Inspect the 318 energized branches. The model gives 59 alerts, the AC solve identifies 58 overloads, and their overlap is 58. Across the complete 48-dispatch test set, 990 of 1,001 overloads were detected with 15 false alerts. **Graph learning → Benchmarks** includes the aggregate confusion counts, F1 and accuracy.
4. Open [RTS-24 contingencies](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/AEGLab?case=ieee24&study=contingencies) and run the circuit sweep to inspect individual outage solutions.
