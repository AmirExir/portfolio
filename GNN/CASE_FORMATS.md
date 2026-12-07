# Case formats and operating-point seeds

## Which case does the GNN solve?

The Streamlit transmission voltage screen loads the public synthetic ACTIVSg2000 case from MATPOWER 8.1. It verifies the file hash, converts the case to pandapower, and solves an intact AC reference. The GNN then scores the proposed operating point. **Verify against AC power flow** runs an additional Newton–Raphson solve on that proposal so you can inspect predicted and observed violations side by side. This checkpoint scores the matching ACTIVSg2000 source. Use AEGLab’s study-specific file controls to open another network, and establish training data and held-out validation before using a GNN on it. [Transmission predictor](predict_activs.py) · [Case reader](activs_source.py)

## What does seed 12345 do?

`12345` is the default number used to generate a repeatable scenario. In the transmission voltage screen, the seed and scenario index together determine the load multiplier, local load adjustments, resulting generator redispatch and candidate line opening. Changing the seed or index samples a different operating point with the same trained model.

For seed **12345** and index **0**, the global load multiplier is **0.9454672** before individual load adjustments. Comparing **intact** with **line-open** keeps the load and dispatch schedule fixed. The latter opens source branch row **1493** (MATPOWER, counting from 1), between buses **5375** and **5346**. Reproducing this example requires the same case and scenario-generator version. [Scenario generator](activs_source.py)

## Vendor case workbench

For the case editor, choose **Steady state → Open study files → Open uploaded case**. The toolbar exposes equipment edits, AC power flow, N−1 studies and Save As. It accepts eligible MATPOWER v2, PTI 32/33 RAW, full PSLF EPC and the matching public February 2018 PowerWorld AUX. For RAW 34/35 and RAWX 35, AEGLab displays original bus and circuit records and saves native constant-power load edits. Open the derived file in PSS®E to calculate a fresh operating point. To add companion files, open **Dynamics**, **EMT** or **Short circuit** and choose **Open study files**. The second upload field accepts matching PSS®E model files, PSCAD workspace members or ordered ASPEN changes for the selected study. **Dynamics** accepts qualified RAW/DYR pairs. **EMT** accepts supported RLC netlists and PSCAD projects or ASCII channels. [Study instructions and file roles by software](AEGLAB_HELP.md) · [Local setup](AEGLAB.md)

Open **Project → Vendor cases** and select the source software. PSS®E and PSCAD have links to their applicable study loaders. The PSLF, PowerWorld and ASPEN sections also offer a source-record inspector. Select a bus to draw its immediate neighbors, including parallel circuits and open devices where the reader exposes them. The source tables and downloadable report retain the case hash. Use **Replay saved AC state** on an eligible EPC or the fingerprinted public PowerWorld examples to compare calculated voltages with the archived state. The hosted workbench serves public examples. [Open the workbench](https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/Case_workbench)

| Source model | Tested use and scope |
| --- | --- |
| Siemens PSS®E | Eligible PTI 32/33 RAW cases support steady-state AC power flow. RAW 34/35 and RAWX 35 support source inspection and load editing. The Dynamics workspace can use a matching RAW/DYR pair with supported models and the configured ANDES worker. [PSS®E file and event guide](AEGLAB_HELP.md) |
| PSCAD | Open PSWX workspaces, PSCX case projects and PSLX libraries. Inspect a native schematic or review an existing INF/OUT channel set. Executing the original project needs an automation-capable PSCAD installation. [EMT study and solver details](FREE_EMT.md) |
| GE PSLF `.epc` | Read a full counted EPC network and inspect original bus, circuit and equipment records. Pandapower independently replays eligible fixed-control states. The June 2016 public example has 2,007 buses and 3,043 branches. Its AC terminal flows were also checked against a separate MATPOWER export from the same release. PSLF dynamic `.dyd` libraries and automatic native control sequences require their own simulation. [PSLF setup and validation](PSLF_CASES.md) |
| PowerWorld `.pwb` and `.aux` | Read recognized PWB binaries and complete AUX files on Mac, Windows or Linux. The June 2016 PWB example retains 2,007 buses and 3,043 branches, but the binary reader omits the reference-bus designation. A replay restricted to this exact binary uses bus 1 from the matching publisher export and compares all 3,043 circuit flows against that file. The February 2018 AUX example independently solves 2,000 buses and 3,206 branches and reports both-end MW/Mvar and loading against source Rate A. A licensed Windows SimAuto path can export PWB to PTI33 RAW. [PowerWorld setup and validation](POWERWORLD_CASES.md) |
| ASPEN OneLiner `.olx` and `.olr` | Inspect full v15 OLX XML exports. The example contains four synthetic buses, parallel circuits, a transformer and an open switch. Original GUIDs identify equipment. Unsupported display classes appear in the record inventory. In AEGLab, **Short circuit** solves supported OLX sequence networks with explicit source impedances. Native OLR fault studies and ordered ADX/CHF changes use the licensed Windows OlxAPI bridge. ADR attachments block execution until their engineering meaning can be resolved. Native acceptance and relay coordination remain separate vendor studies. [ASPEN setup and validation](ASPEN_CASES.md) |

To open a controlled file, run a private instance, select **My case**, choose the appropriate format and press **Read my case**. Private input is processed in the selected instance and kept out of the shared example cache. The upload interface accepts up to 32 MiB. Each CLI documents its own limits.

```sh
.venv/bin/python -m pip install -r GNN/requirements.txt
GNN_ENABLE_CASE_UPLOAD=1 .venv/bin/python -m streamlit run GNN/app_streamlit_gnn_powergrid.py
```

Source inspection and electrical studies are independent of the case-specific GNN checkpoints. Establish source-matched AC references, equipment mappings and held-out performance before training or scoring a new grid. The June 2016 and February 2018 synthetic Texas releases have different electrical inventories.

## Which other files can the engines read?

| File | Available route |
| --- | --- |
| PSS/E `.raw` | ANDES 2.0.0 has explicit readers for RAW revisions 32, 33 and 34. Other revisions fall back to its v33 reader with a warning. Its importer covers a subset of equipment and controls. The pandapower 3.2.1 converters listed upstream include MATPOWER/PYPOWER and CGMES. A native PSS/E reader is absent from this installation. [ANDES reader](https://github.com/CURENT/andes/blob/v2.0.0/andes/io/psse.py) · [pandapower converters](https://pandapower.readthedocs.io/en/v3.2.1/converter.html) |
| PSS/E `.dyr` and user-model `.dll` | ANDES can pair a RAW with supported dynamics records from its matching DYR. Unsupported DYR models can be skipped with a warning. A compiled PSS/E user-model DLL requires a compatible PSS/E environment or a separately implemented and validated equivalent for ANDES. [ANDES RAW/DYR example](https://docs.andes.app/en/v2.0.0/tutorials/05-data-and-formats.html#loading-pss-e-files) · [Model mappings](https://github.com/CURENT/andes/blob/v2.0.0/andes/io/psse-dyr.yaml) |
| PSS/E `.sav` and `.rawx` | AEGLab inspects RAWX v35 and saves eligible load edits. A SAV needs licensed PSS®E. Use a compatible PSS/E installation to export a supported RAW revision. This repository also includes a separate Windows wrapper that loads a copy of a SAV in licensed PSS/E, runs FNSL and checks convergence. [ANDES format dispatcher](https://docs.andes.app/en/v2.0.0/_modules/andes/io.html) · [SAV validator](../psse_validate_case.py) |
| PSCAD `.pscx`, `.pslx`, `.pswx` | AEGLab can launch an operator-configured case with its libraries on a licensed Windows PSCAD installation. Native Windows acceptance remains outstanding. The Open menu reads PSCX and PSLX schematic definitions, component positions, wires and literal parameters. Save As writes and reopens a native copy. The model-file view lists PSWX project references and simulation sets and opens matching attached members. Running the original simulation sets requires PSCAD. Use the AEGLab channel reader to inspect an ASCII INF and matching OUT blocks. [AEGLab native engine and input setup](AEGLAB.md#stability-and-emt) · [PSCAD file and library guide](https://www.pscad.com/webhelp-v502-ol/PSCAD/Migrating_from_Older_Versions/Importing_X4_Projects_to_V5.htm) |
| OpenDSS `.dss` | The project's unbalanced feeder workflow uses DSS-Python and pinned OpenDSS input files. [Feeder study](UNBALANCED_FEEDER.md) · [DSS-Python example](https://dss-extensions.org/DSS-Python/examples/GettingStarted.html) |

Before using a converted engineering case, reconcile source bus numbers, parallel circuit and machine IDs, statuses, equipment counts, taps and phase shifts, control modes, and normal/emergency ratings. Compare bus voltage magnitudes and angles, terminal MW/Mvar and slack output against the native solved case. For dynamics, also compare the model inventory, initialization and responses to the same disturbance. Preserve any omitted devices or model warnings in the study record.

### Replay a supported static RAW export

Use the project's isolated ANDES 2.0.0 Python environment. This extra route accepts PTI32/33 text base cases with one swing, locally regulating generators, constant-power loads and supported fixed branches. It rejects populated unsupported sections, remote generation regulation, line terminal shunt admittance, and unsupported transformer/control combinations before publishing results. ANDES runs with PV reactive-limit conversion enabled and automatic constant-impedance load conversion disabled. Area schedules are descriptive. This is a voltage replay of a static network. It reports the maximum difference against the voltage values present in the RAW file and preserves original bus IDs. An unsolved source may contain initialization values only. A converged replay requires separate review of native branch flows, limits, control behavior, and study criteria.

```sh
/tmp/gnn-dynamics/bin/python -m GNN.raw_interchange /path/to/export.raw --output /tmp/new-voltage-replay.json
/tmp/gnn-dynamics/bin/python -m unittest GNN.tests.test_raw_interchange -v
```

The ANDES-distributed Kundur revision-32 case reproduced all ten source buses and fifteen branch and transformer records. Maximum departure from the stored voltage magnitudes was 0.0000081 pu for this static replay. [Pinned ANDES RAW importer](https://github.com/CURENT/andes/blob/v2.0.0/andes/io/psse.py)

## Reproduce the PSS/E import test

In the isolated Python 3.12 environment described in the [dynamics guide](DYNAMICS.md#reproduce), run this Python example. Both inputs ship with ANDES 2.0.0. The first run generates a numerical-code cache in the virtual environment.

```python
from pathlib import Path
import sys

import andes

system = andes.load(
    andes.get_case("kundur/kundur.raw"),
    addfile=andes.get_case("kundur/kundur_full.dyr"),
    default_config=True,
    no_output=True,
    pycode_path=str(Path(sys.prefix) / "pycode"),
)
assert system is not None and system.PFlow.run() and system.PFlow.converged
print({name: model.n for name, model in system.models.items() if model.n})
print("Bus voltage range (pu)", min(system.Bus.v.v), max(system.Bus.v.v))
system.TDS.config.tf = 0.2
assert system.TDS.run() and system.TDS.initialized and not system.TDS.busted
assert system.exit_code == 0 and abs(float(system.dae.t) - 0.2) < 1e-9
```

On December 5, 2026 the revision-32 RAW case (100 MVA, 60 Hz) converged with 10 buses and 15 ANDES branch rows. The DYR loaded four GENROU machines, four TGOV1 governors and four EXDC2 exciters. The solved voltage range was **0.95400016–1.00000002 pu**. Integration initialized and reached **0.2 s** before the first scheduled event. The separate [disturbance study](DYNAMICS.md) documents the fault, switching sequence, voltage recovery and modal results for the bundled workbook.
