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
