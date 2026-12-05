# PSLF EPC case import

The project opens a complete, counted-section GE PSLF EPC text export with PowerIO 0.12.5. It exposes the original bus numbers, names, nominal kV, saved voltages, equipment IDs, circuit endpoints, section IDs, statuses, Rate 1 ratings and reader diagnostics. A fixed-state Newton–Raphson AC replay is available for eligible positive-sequence networks. The replay uses pandapower 3.2.1. The reader handles data without running EPCL commands. [GE Vernova PSLF](https://www.gevernova.com/consulting/software/pslf) · [Pinned PowerIO reader](https://pypi.org/project/powerio/0.12.5/) · [PowerIO format fidelity](https://powerio.dev/guide/format-fidelity.html)

## Replay a public case or inspect a local export

Run these commands from the repository root with the GNN requirements installed. The first command uses the packaged public EPC. The second shows records from an authorized local case. Use a new JSON output path on every run. The optional `--replay` runs the comparison, and `--frequency-hz` sets the study frequency (default 60 Hz).

```sh
.venv/bin/python -m GNN.pslf_case --replay --output /tmp/pslf-public-replay.json
.venv/bin/python -m GNN.pslf_case /path/to/whole-case.epc --output /tmp/pslf-local-inventory.json
.venv/bin/python -m unittest GNN.tests.test_pslf_case -v
```

Use a complete EPC base case. A solved snapshot is required for comparison with saved voltage magnitudes and angles. In a compatible licensed PSLF installation, export the original solved state to EPC. A WECC workflow illustrates the Exim → Export EPC operation for its version 18 exchange profile. Other EPC layouts need their own checks. Another local path accepts a supported PSS®E RAW export produced by the vendor software. [WECC export example, p. 12](https://www.wecc.org/sites/default/files/documents/program/2024/DDVM_2030_ADS_PCM_9-13-2021_V3.1.pdf#page=12) · [NERC PSLF RAW export, Appendix B](https://www.nerc.com/globalassets/who-we-are/standing-committees/rstc/pas/sri_enhancements_october_2020.pdf) · [Local RAW interchange](raw_interchange.py)

### Interpretation

The replay holds saved local PV/reference bus voltage magnitudes and schedules fixed. It also holds transformer tap and phase-shifter settings and switched-shunt susceptance at their saved values. Automatic interchange, control actions and reactive-limit switching are disabled. PowerIO 0.12.5 uses 1 pu for generator voltage in its EPC-to-PYPOWER projection; the study explicitly supplies the original saved magnitude at each regulated bus. Consequently agreement there follows from that boundary condition. PQ bus magnitudes and relative voltage angles across the grid provide an independent check on the reduced network. The source and replay columns appear separately.

The acceptance band for this interchange check is a maximum absolute difference of **0.0001 pu** and **0.01 degrees** on bus angles relative to the same slack. These are numerical replay tolerances. The command returns a failing exit status on a requested replay that misses them. It retains the mismatch metrics when a numerical solution exists. For unsupported equipment or incomplete input the result distinguishes a blocked replay from a successful solve. Source statuses, omitted sections, fixed-control assumptions, solver version and hashes travel with the result. Terminal MW and Mvar follow original circuit orientation. Branch loading uses the greater of the two terminal MVA values divided by the source Rate 1. A missing or unbounded rating leaves the percentage empty.

The supported replay profile requires one energized island, one reference bus, in-service branches and constant-P/Q loads. Unsupported populated sections, multi-section branches, unverified transformer types, and offline loads/shunts that the PYPOWER aggregation would otherwise count are flagged. A new case may converge and still differ from its source. Native control response, contingencies, sequence data, fault current and PSLF dynamics (`.dyd`, user models or EPCL) require separate model coverage and native-solver comparisons. The existing GNN checkpoints use another source case and have no training or qualification on this import.

## Texas2000 June 2016 evidence

The compressed example contains the original unmodified EPC bytes from the Texas A&M June 2016 release. Its case inventory is **2,007 buses, 2,481 branch/line rows, 562 transformer rows, 282 generator rows, 1,417 load rows and 41 switched-shunt rows**, on a 100 MVA base. The separate 2018 ACTIVSg2000 GNN case has different bus numbers and branches. Texas A&M provides these entirely synthetic cases for commercial or noncommercial use. Case authors are A. B. Birchfield, T. Xu, K. M. Gegner, K. S. Shetye and T. J. Overbye. [Publisher, use terms and June 2016 download](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000/) · [Original study](https://doi.org/10.1109/TPWRS.2016.2616385)

The December 2026 test matched every EPC bus to its original number, voltage base, and saved state. PowerIO reported five retained-source findings concerning fixed switched-shunt behavior and the area, zone, transaction and owner sections. All were recorded. Maximum voltage magnitude error was **0.00000286 pu** and maximum relative-angle error was **0.0002392°**. The AC voltage range was **0.970145 to 1.049055 pu**.

The publisher's same-release MATPOWER export contains saved MW/Mvar at both ends of every branch. The separate comparator joins all **3,043** records on ordered original bus pairs and occurrence within parallel circuits. The observed maximum absolute differences were **0.03169 MW** and **0.03136 Mvar** at the from ends, and **0.03321 MW** and **0.02913 Mvar** at the to ends. The check uses an absolute 0.05 MW or Mvar tolerance on each channel. The matching source MATPOWER file ships compressed with the PowerWorld example. The same check also accepts the original uncompressed file from the publisher. To reproduce, run

```sh
.venv/bin/python -m GNN.pslf_case --compare-demo-matpower GNN/demo/powerworld/Texas2000_June2016.m.gz --output /tmp/pslf-checked-terminals.json
```

| Public source | SHA-256 |
| --- | --- |
| June 2016 source ZIP | `82c25e3fbae6a9d1d8aab42b1cc857b8dff3db60127ef0fa43eee4dc8e208ba7` |
| Original EPC after decompression | `e47092c9fe3771eb6e877156e7689523963abe5710e1419cba7e484e0341f0a8` |
| Original MATPOWER companion | `e3d7578f659ddfe13a0e9bd2ff6c8feba195c584d3ca554382ac968d6a2150a3` |
