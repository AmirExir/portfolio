# ASPEN OneLiner and Power Flow cases

## Inspect an OLX case

The case-file workspace reads a full ASPEN v15 `.olx` XML export. The input can originate in OneLiner or ASPEN Power Flow. The reader identifies buses and the terminals of lines, two-winding transformers, phase shifters and switches by their source GUIDs. Two different buses can have the optional bus number zero. Parallel circuits keep their original circuit strings and individual object GUIDs. The service flag and switch position determine the displayed state. A missing flag is shown as unknown. [ASPEN v15 file definitions, §11.1](https://www1.aspeninc.com/man/1lv15/111olxandadxdatafiles.htm) · [XML tables and counts, §11.2](https://www1.aspeninc.com/man/1lv15/112olxandadxdatasections.htm) · [Field definitions, §11.3](https://www1.aspeninc.com/man/1lv15/113olxadxdatafieldsdescription.htm)

The complete record inventory includes counts for source tables outside the two-terminal display, including three-winding transformers, mutual coupling and relay records when present. They contribute to inventory counts only. Source rating 1 is in amperes on lines and in three-phase MVA on transformers and phase shifters. The switch rating is in amperes. A zero source rating is retained and provides no usable limit. Establish the applicable normal and emergency ratings in the native model. The parser does not interpret the equipment’s protection settings.

The source may contain real and imaginary components of a stored power-flow bus voltage. When both fields are present, the derived magnitude and angle carry the `stored_` prefix. Their provenance and scenario depend on the source export. The OLX inspector runs neither an AC power flow nor a fault simulation, and derives no violation labels from stored fields. The existing GNN checkpoints are case-specific. For a new grid, obtain source-matched reference operating points and test a suitable model on held-out scenarios.

The portable example is [a synthetic four-bus OLX topology fixture](demo/formats/aspen_sample.olx), authored for this project using the documented field layout. It includes two parallel 115 kV circuits, a 40 MVA transformer, and an open switch. One line is out of service. There is one inventory-only load. The example contains no solved operating point and has not been round-tripped through a licensed ASPEN installation. Its SHA-256 is `f82f1e271b255ee2a4705a91363cf25acfe720fbd631721447d167c00776a8e2`.

```python
from pathlib import Path
from GNN.aspen_case import inspect_olx

case = inspect_olx(Path("GNN/demo/formats/aspen_sample.olx").read_bytes())
print(case.inventory, case.inventory_only, case.base_mva)
print(case.buses[["bus_id", "bus_number", "name", "nominal_kv"]])
print(case.branches[["kind", "circuit_id", "status", "rating_a", "rating_mva"]])
```

The reader requires a complete v15 table inventory, a positive system MVA base and unambiguous source GUIDs for the displayed equipment. It verifies table counts, duplicate identifiers and terminal references. It accepts up to 32 MiB, 400,000 XML elements and a nesting depth of 40. The upload controls may impose a smaller limit. For a bounded study area, export the approved area from the native tool and record whether the selected boundary includes tie lines. An ADX stores edits against a base. Apply it to a copy of the correct OLR in native Case Builder and export the resulting full OLX.

## Open native OLR on a licensed workstation

ASPEN publishes a downloadable native case with inverter-based resources. The file at the linked revision has 28,183 bytes and SHA-256 `70ef3bd43daf57e829eeb87431772d12bb43bb633461bf921f86b77f5ed29cfd`. This file was retrieved and hashed. A licensed OneLiner run of that case is still needed to qualify the native export path. [ASPEN publisher's SAMPLE30_withIBR.OLR](https://github.com/aspeninc/pyOlxAPI/blob/c630555c3cab0aaf811fd338ff682474ea781ce1/Python/NetworkReview/SAMPLE30_withIBR.OLR)

Open a copy of the `.olr` in licensed OneLiner and use **File → Export → Network Data** to write a full ASPEN XML (`.olx`) file. Keep the source case, exported file, scope and vendor messages together. A read-only CLI is also available on a Windows machine with the matching OneLiner Python API and license. Configure the vendor’s Python environment so `import OlxAPI` succeeds, then run from the repository root. The two Windows paths below are example local locations. [ASPEN API setup](https://www1.aspeninc.com/web/images/downloads/UserDownloads/OneLiner_PythonAPI_Setup_2024-07-24.pdf) · [ASPEN EXPORTNETWORK command](https://www1.aspeninc.com/man/ps15o/functionrun1lpfcommandexportnetwork.htm)

```powershell
python -m GNN.export_aspen_olr "D:\studies\SAMPLE30_withIBR.OLR" "D:\studies\SAMPLE30_withIBR.olx"
```

The CLI uses the installed OlxAPI in a dedicated process, opens the input read-only, rejects case-read anomalies and requests all network and relay records. It checks the vendor return codes and the generated file’s root element, closes the input case and publishes the completed export to a new path on an NTFS-compatible volume. Local tests exercise this call contract via an API test double. No proprietary DLL or license is included. [Publisher's Python wrapper](https://github.com/aspeninc/pyOlxAPI/blob/c630555c3cab0aaf811fd338ff682474ea781ce1/Python/OlxAPI.py)

## Import for balanced AC verification

For a power-flow-capable case, use the vendor's **Check → Data Compatibility** and export the desired network as PSS/E RAW revision 32 or 33. Preserve the separate SEQ for sequence studies. Reconcile bus-number and circuit-ID assignments, zero-impedance switch substitutions, generator dispatch, limits, ratings, transformer controls and terminal MW/Mvar with a native solved operating point. A fault-study case may lack dispatch or continuous ratings. Validate acceptance of the actual exported RAW before using any resulting AC labels. [Project RAW/DYR workflow](CASE_FORMATS.md) · [ASPEN v15 export options and conversion changes](https://www1.aspeninc.com/man/1lv15/exportnetworkdatacommand.htm)

Run the portable tests with `.venv/bin/python -m unittest -v GNN.tests.test_aspen_case`.

## Run a bus short circuit in AEGLab

Open **Short circuit** to run the included [two-bus OLX fault example](demo/formats/aspen_fault_example.olx). To use your own model, choose **Open case**, select an OLR or full OLX as the base, attach the associated ADX or CHF files in the order you want applied, and open the ASPEN project. The file table gives that order, file sizes, roles, and SHA-256 hashes. The original files are available for download. The ASPEN desk accepts up to 16 files totaling 32 MiB.

| Input | Role in the fault desk |
| --- | --- |
| OLR | Native base. Reading its buses and running faults requires a configured licensed Windows installation of ASPEN OneLiner v15. |
| OLX | Full v15 XML network. Inspect topology locally, run a supported local fault study, or use the native engine. |
| ADX, CHF | Ordered network changes applied to a temporary copy by OlxAPI. A native read error or warning stops the study. |
| ADR | Retained as supplied. The cited OneLiner file and Case Builder references do not establish its role. Execution is blocked while it is attached. Check the producing application and its export type before using the bundle. |

See the [OneLiner v15 file list, §2.3](https://www1.aspeninc.com/man/1lv15/23files.htm), [Case Builder command](https://www1.aspeninc.com/man/1lv15o/casebuildercommand.htm) and [ASPEN Python API, including ReadChangeFile and DoFault](https://github.com/aspeninc/pyOlxAPI/blob/c630555c3cab0aaf811fd338ff682474ea781ce1/Python/OlxAPI.py).

### Local scope and reference result

The portable CPU engine uses SciPy sparse LU to obtain the driving-point impedance at the selected bus. It supports classical three-phase, B–C line-to-line, A-to-ground, and BC-to-ground bus faults on complete OLX networks made of lines and synchronous generator units. It requires explicit service flags, terminal shunts, machine ratings, subtransient impedances, and generator-group current limits. A positive generator current limit requires the native engine. Unbalanced faults also require negative-sequence machine impedance. Ground faults require explicit zero-sequence series and shunt values on lines and zero-sequence and neutral impedances on each synchronous machine. Generator neutral impedance is converted from physical ohms and contributes three times its value to the zero-sequence branch. BC-to-ground joins B and C before the common ground impedance. Lines use the same model in both sequences. Equipment classes outside the implemented network model stop the solver. The UI accepts prefault positive-sequence magnitude at the fault bus, referenced to phase A at zero degrees, and fault R and X in ohms. The study uses no prefault dispatch solution, voltage factor, machine decrement, DC offset or GNN. [ASPEN OLX field definitions, §11.3](https://www1.aspeninc.com/man/1lv15/113olxadxdatafieldsdescription.htm)

On the example, select **102 · DEMO EAST · 115 kV** and leave prefault voltage at 1 pu and fault impedance at zero. System base is 100 MVA and each bus is 115 kV. The 50 MVA unit has positive-sequence subtransient impedance 0.01 + j0.10 pu and negative-sequence impedance 0.01 + j0.12 pu on its own base. The line is 0.01 + j0.10 pu on the system base. The sums at DEMO EAST are Z₁ = 0.03 + j0.30 pu and Z₂ = 0.03 + j0.34 pu. The unit’s internal zero-sequence impedance is 0.01 + j0.04 pu on its rating, its neutral is 0.22 + j0.44 Ω, and the line zero-sequence impedance is 0.03 + j0.30 pu. The example data are authored for testing.

| Bolted fault at bus 102 | AEGLab phase RMS (kA) | Independent DSS C-API FaultStudy phase RMS (kA) |
| --- | --- | --- |
| Three-phase | A, B, C each 1.66517388 | A, B, C each 1.66517411 |
| Line-to-line B–C | A 0.00000000, B and C 1.35276389 | A 0.00000000, B and C 1.35276411 |
| A-to-ground | A 1.45326123, B and C 0 | A 1.45326123, B and C 0 |
| BC-to-ground | A 0, B 1.57919360, C 1.53271849 | A 0, B 1.57919373, C 1.53271861 |

The reference test constructs a separate DSS circuit in ohms. It reads the three-phase short-circuit currents and connects the faulted phases using the DSS phase-domain bus impedance matrix and open-circuit voltages. Tests compare complex phase currents for each connection both bolted and with a 1 + j0.5 Ω fault impedance. For the local result, the downloadable JSON includes input hashes, time, runner hash, study assumptions, sequence impedance and per-phase RMS kA and angle. The CSV carries the case-set hash and scenario with each phase. Changes to the bus or fault settings require a fresh run.

### Configure the native v15 engine

Use a private Windows AEGLab installation with licensed OneLiner v15.8 or newer in the v15 series. The bridge checks the native fault convergence flag introduced in v15.8. [ASPEN v15.8 release notes](https://www1.aspeninc.com/web/images/downloads/SoftwareRelease/Whatsnew1LPF_V1508.pdf) Point the app at the Python executable in which the matching ASPEN-supplied OlxAPI wrapper is importable. If vendor discovery needs a program directory, set AEGLAB_ASPEN_DIR too. For example, set these in the PowerShell process used to launch AEGLab.

```powershell
$env:AEGLAB_ASPEN_PYTHON = 'C:\path\to\vendor-python\python.exe'
$env:AEGLAB_ASPEN_DIR = 'C:\path\to\ASPEN\1LPFv15'
```

Choose **ASPEN OneLiner · licensed Windows → Read working case in OneLiner**. AEGLab opens a session-specific temporary copy, applies changes in listed order, and exports the working OLX for inspection. Choose a fault bus by its source GUID, review the OneLiner fault preferences on the study host, and run the fault. The native worker repeats the same case and changes in a fresh process, checks convergence, and requests ABC current from the total fault handle. It supports intact three-phase, B–C line-to-line, A-to-ground and BC-to-ground bus faults. The native result includes the vendor description with fault options. Each native invocation has a 180-second timeout. Compare the first study on each accepted vendor installation with a run made directly in OneLiner using the same input order, options and impedance. The native call sequence is exercised by a test double. A licensed Windows result has yet to be verified for this adapter. [Vendor current retrieval interface](https://www1.aspeninc.com/man/olx/functiongetsccurrent.htm)

To reproduce the portable and GUI checks, run `.venv/bin/python -m unittest -v GNN.tests.test_aspen_fault GNN.tests.test_aspen_case`. Install `GNN/requirements-dss.txt` to include the independent DSS reference.


## Reopen a fault definition

**Short circuit → Open study files** accepts a full OLX with an optional v15 FLT for the portable solver. Open the bundled [network](demo/formats/aspen_fault_example.olx) and [fault definitions](demo/formats/aspen_fault_example.flt) together, select a named bolted bus fault and choose **Run short circuit**. The adapter matches bus name and nominal kV to the source GUID and retains the original file identities. In manual mode a single in-service line can be opened before the sequence network is assembled. A source-free faulted island yields an explicit diagnostic. See [accepted FLT records and restrictions](AEGLAB_HELP.md#flt--fault-specifications) and [OneLiner v15 Appendix I.2](https://www1.aspeninc.com/man/1lv15/i2faultspecificationfileformat.htm).
