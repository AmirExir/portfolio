# PowerWorld cases

From **Case workbench**, choose **PowerWorld · PWB** or **PowerWorld · AUX**. Run the public example to inspect the original bus numbers, branch terminals, data-reader diagnostics and stored bus voltages. **AC replay** performs an independent Newton–Raphson solve on the specified public case and displays the solved bus voltages and both terminal powers for each circuit. The GNN checkpoints used on the transmission screen were trained on a separate MATPOWER release.

## Accepted inputs

| Route | Scope |
| --- | --- |
| Local PWB or AUX inventory | PowerIO 0.12.5 decodes supported binary vintages and PowerWorld text records on Mac, Linux and Windows. The reader reports its projected bus, circuit, generator, load and shunt counts. Circuit UIDs are reader identifiers. The PWB binary layout is reverse engineered. Source bus names, unit and circuit codes, reference-bus status, advanced controls, discontinuities and protection models require comparison against a native case. Warnings are included in the report. [Format coverage](https://powerio.dev/guide/format-fidelity.html) |
| Qualified public PWB or AUX replay | The two original inputs below are matched by the SHA-256 of their uncompressed bytes. Each example replays the exact archived base condition. The solver uses recorded MW schedules and holds shunt positions and generator reactive-limit modes fixed. Both DC initialization and final AC results are calculated locally. |
| Other native PWB cases for steady-state study | On Windows, licensed PowerWorld Simulator with the SimAuto add-on can open a case copy and export a new PTI33 RAW. Use the project's supported RAW workflow after reconciling the native inventory, controls and solution. In Simulator, the manual alternative is **File → Save Case As → PTI RAW 33**. [PowerWorld case formats](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Case_Formats.htm) · [SimAuto SaveCase](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/SaveCase_Function.htm) |
| PWD or partial AUX | PWD describes a display. An AUX can hold a complete case, just a few equipment updates, scripts or display data. An inventory of a partial AUX describes only its decoded objects. Importing as in-memory data leaves scripts unexecuted. [PowerWorld AUX files](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Auxiliary_Files.htm) |

### June 2016 PWB

`demo/powerworld/Texas2000_June2016.pwb.gz` stores the unmodified binary from the official June 2016 Texas 2000 archive. Its SHA-256 after decompressing is `173cc2d98d0b1e83cdb504948d9b3394d82f07bd885cecbd4840c30d9e214556`. Its 2,007 buses and 3,043 source branches differ from the later 2018 case. The native binary and its paired AUX yielded identical oriented two-terminal equipment counts, including parallels, and 282 generators, 1,417 loads and 41 shunts. Source MW demand was 49,775.5550 in the PWB and 49,775.5490 in the rounded AUX.

PowerIO 0.12.5 classifies the native PWB's reference bus as PV. The same release's AUX identifies bus 1 as slack, as does its independently published MATPOWER export. The qualified PWB replay reads that reference ID from the hash-checked companion and reports the override. Names shown as **companion names** come from its bus table. The generator setpoints, equipment impedances, loading and initial control modes come from the PWB. All 282 generator units are online in this archived condition.

The AC replay matched all stored PWB bus magnitudes within 0.0000000040 pu and angles within 0.0000026 degrees. Its independently solved MW/Mvar entering both ends of every circuit matched the published MATPOWER terminal table within 0.0050 MW or Mvar. The table rounds flows to 0.01. The comparison checks oriented terminal pairs, parallel multiplicity and series R/X and charging before comparing each row. `demo/powerworld/Texas2000_June2016.m.gz` retains the original source bytes with decompressed SHA-256 `e3d7578f659ddfe13a0e9bd2ff6c8feba195c584d3ca554382ac968d6a2150a3`.

### February 2018 AUX

`demo/powerworld/ACTIVSg2000-2018.aux.gz` stores the original AUX with decompressed SHA-256 `4cfa04232705f058f73e616452e732fe240c0bf8354ca63d4f533f86a2085cdc`. The read-only case reader extracts the Bus, Gen, Load, Shunt and Branch tables. The source contains 2,000 buses, 2,345 lines, 861 fixed transformers, 1,350 constant-power loads, 157 shunts and 544 generator records. The archived topology has all 3,206 circuits in service, 432 generators online and a scheduled load of 67,109.235 MW.

The model uses 100 MVA and 60 Hz. All transformers have nominal unity tap, zero phase shift and 100 MVA impedance base in this specific source. The line model includes charging. Online generators on the same bus share one terminal-voltage setpoint. Their 392 bus-level equivalents sum MW, scheduled Mvar and upper/lower Q capability; the report retains the 544 original unit IDs/statuses. At 164 generator buses the archived Mvar is within 0.001 Mvar of an aggregate reactive limit, which fixes Q in this replay. Other regulating buses hold their recorded generator voltage setpoints. Generator reactive-limit mode switching, shunt switching and dispatch changes are outside this fixed-control base snapshot.

The accepted voltage range was 0.97193947–1.03999996 pu. Maximum absolute errors against 2,000 independently archived AUX bus magnitudes and angles were 0.000007008 pu and 0.00007582 degrees. All 3,206 terminal pairs were checked: pandapower solver tables versus complex terminal powers independently reconstructed using the archived phasors and each source circuit's π parameters. Maximum terminal discrepancies were 0.000654 MW and 0.02056 Mvar. This AUX omits saved branch MW/Mvar measurements. The MATPOWER 8.1 GNN case uses another operating point and cannot serve as a branch-flow reference for this replay. The branch reports use maximum terminal MVA divided by rating set A.

## Reproduce locally

Install `GNN/requirements.txt`. Use a new output filename for each run.

```sh
python -m GNN.powerworld_case inventory GNN/demo/powerworld/Texas2000_June2016.pwb.gz --output pwb-inventory.json
python -m GNN.powerworld_case replay-pwb --output pwb-ac.json
python -m GNN.powerworld_case replay --output aux-ac.json
python -m unittest GNN.tests.test_powerworld_case -v
```

To export a different PWB on a licensed Windows workstation install `pywin32` in the SimAuto Python environment and run `python -m GNN.powerworld_case export-raw study.pwb --output study-pti33.raw`. The bridge opens a temporary local copy, calls `SaveCase` with overwrite disabled, checks the PTI revision, and publishes a new file. Automated tests cover the result contract and refusal to overwrite. A licensed Windows integration run remains outstanding. Reconcile branch IDs, status, normal and emergency ratings, taps, distributed slack and control modes against native results before a new grid is evaluated by a GNN.

Both examples are synthetic data by A. B. Birchfield, T. Xu, K. M. Gegner, K. S. Shetye and T. J. Overbye. Texas A&M distributes the synthetic cases for commercial or noncommercial use. The PWB and MATPOWER inputs are in the **previous version (June 2016)** archive. The February AUX is retained by the pinned public mirror. [Publisher, use terms and original archive](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000/) · [Original study](https://doi.org/10.1109/TPWRS.2016.2616385) · [Pinned AUX source](https://github.com/victoriahunt/test/blob/dcbbf4969d3d2882299d85ac322b3a26c9a182d4/ACTIVSg2000.aux)
