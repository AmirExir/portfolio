# Network geography and topology

The explorer joins each drawing to the same source bus and branch IDs used by its screening workflow. A bus neighborhood follows physical connections, including open devices, so an engineer can inspect both terminals of an opening. Parallel source branches keep separate identifiers. Bus and circuit status come from the case and the selected study condition. Loading percentages, voltage magnitudes and alarms come from the corresponding scoring or verification workflow.

## ACTIVSg2000 transmission

The electrical case is the August 9, 2018 ACTIVSg2000 release distributed with MATPOWER 8.1. All 2,000 buses, their source names and nominal kV, and all 3,206 oriented branch records come from the packaged MATPOWER file. An identifier such as `branch:1493` is its **one-based MATPOWER branch row**. This stable row ID distinguishes parallel branches. MATPOWER omits utility circuit IDs. The normal MVA rating is RATE_A. [MATPOWER case, release attribution and CC BY 4.0 notice](https://github.com/MATPOWER/matpower/blob/8.1/data/case_ACTIVSg2000.m)

The source has 2,345 physical lines and 861 transformers. The validated pandapower conversion represents 2,359 same-voltage branches as line elements, including 14 source transformers with unit tap, and 847 cross-voltage branches as impedance elements. The voltage study selects its sampled opening from the solver line table. The intact thermal study keeps all 3,206 branches in service. Row 1493 in the seed 12345, index 0 voltage line-opening example runs from bus 5375 to bus 5346. A schematic neighborhood around bus 5375 also contains buses 5026 and 5199.

The public file `demo/ieee/activsg2000_station_coordinates.csv` associates each of those bus IDs with its synthetic station ID, latitude and longitude in decimal degrees. The source is the February 3, 2018 ACTIVSg2000 PowerWorld AUX distribution as preserved by a public mirror. Its `Bus.SubNum` joins to `Substation.SubNum`. Every bus record also repeats its station coordinates. The map uses those station points directly. Buses at one station can overlap. Straight transmission connections indicate source bus pairs. The dataset supplies no surveyed tower paths. [Pinned AUX mirror](https://github.com/victoriahunt/test/blob/dcbbf4969d3d2882299d85ac322b3a26c9a182d4/ACTIVSg2000.aux)

The February and August releases were matched by all 2,000 original bus numbers, exact bus names, nominal voltage to within 0.00001 kV, and the complete multiset of 3,206 oriented source branch endpoints and equipment types, including parallel multiplicities. Each of the 1,250 station IDs is unique and referenced. Every bus's repeated latitude and longitude agree with the station table within 0.000001°. The companion contributes only display coordinates and station identifiers. The solver continues to use the pinned MATPOWER release for all electrical data. The earlier June 2016 release has different bus IDs and branch topology.

Texas A&M distributes this synthetic case for commercial and noncommercial use. Its network represents a fictional grid on the Texas footprint. Source attribution is A. B. Birchfield, T. Xu, K. M. Gegner, K. S. Shetye and T. J. Overbye, “Grid Structural Characteristics as Validation Criteria for Synthetic Networks,” *IEEE Transactions on Power Systems*, 32(4), 3258–3265, 2017. Texas A&M's visualization paper independently reports 1,250 geolocated substations, 2,000 buses and 3,206 branches for this grid in section II, page 2. [Texas A&M data and use terms](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000/) · [Case publication](https://doi.org/10.1109/TPWRS.2016.2616385) · [Geographic Data Views, section II](https://overbye.engr.tamu.edu/wp-content/uploads/sites/146/2021/01/The-Use-of-Geographic-Data-Views-to-Help-With-Wide-Area-Electric-Grid-Situational-Awareness_ARCHIVE.pdf)

### Reproduce the coordinate export

Run from the repository root. Data extraction reads text tables without executing the AUX or MATLAB files.

```sh
curl -fL https://raw.githubusercontent.com/victoriahunt/test/dcbbf4969d3d2882299d85ac322b3a26c9a182d4/ACTIVSg2000.aux -o /tmp/ACTIVSg2000.aux
python -m GNN.activs_geography /tmp/ACTIVSg2000.aux --output /tmp/activsg2000_station_coordinates.csv
cmp /tmp/activsg2000_station_coordinates.csv GNN/demo/ieee/activsg2000_station_coordinates.csv
```

| File | SHA-256 |
| --- | --- |
| Packaged MATPOWER 8.1 case | `8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b` |
| Pinned February 2018 AUX | `4cfa04232705f058f73e616452e732fe240c0bf8354ca63d4f533f86a2085cdc` |
| Derived bus/station coordinates | `3a92096b6b50ef5d1ee20597fc33b7b0e7a60e963a244f730f1c21d259a89080` |

## Distribution

The Oberrhein models use the same pandapower 3.2.1 factories as the feeder screen. Its 320-bus case includes MV/LV equipment, and its 179-bus case represents the LV networks as loads on MV buses. The explorer includes every source line and transformer, including six lines disconnected by open terminal switches. The model's scored equipment contains 318 and 177 operating branches, respectively. A source line's effective ampacity in kA includes derating and the modeled parallel conductor count. Its displayed MVA equivalent uses nominal bus voltage. Transformer MVA ratings use rated `sn_mva`, parallel unit count and derating. Feeder AC verification uses the solver's own loading percentage. [pandapower Oberrhein model description](https://pandapower.readthedocs.io/en/v3.2.1/networks/mv_oberrhein.html)

For both Oberrhein variants, the 3.2.1 loader documents conversion of the earlier DHDN / Gauss–Krüger zone 3 coordinates (EPSG:31467) to WGS 84 (EPSG:4326). Reprojecting every v2.14.11 bus coordinate with `pyproj.Transformer.from_crs(31467, 4326, always_xy=True)` and joining by the original bus ID reproduced the shipped 3.2.1 longitude and latitude to within 2.2 × 10⁻¹⁴ degrees. The explorer enables the geographic map only for the verified 3.2.1 source hash. It draws 180 of 181 Oberrhein source line shapes. For source line 165 (bus 39 to bus 86), a line-shape endpoint differs from the terminal point by about 0.000861°. The explorer labels this branch as a terminal connector. Transformers also use terminal connectors. Co-located transformer terminals share a point on the map and appear separately in the electrical schematic. [Versioned 3.2.1 factory and conversion comments](https://github.com/e2nIEE/pandapower/blob/v3.2.1/pandapower/networks/mv_oberrhein.py) · [Original substation-variant coordinates](https://github.com/e2nIEE/pandapower/blob/v2.14.11/pandapower/networks/mv_oberrhein_substations.json) · [Original MV-variant coordinates](https://github.com/e2nIEE/pandapower/blob/v2.14.11/pandapower/networks/mv_oberrhein.json)

| Oberrhein source | Original v2.14.11 SHA-256 | Map-enabled v3.2.1 SHA-256 |
| --- | --- | --- |
| 320 buses | `44f87dff90cb34529f3a7b027a2ef58346f1ea43b3cd9e35ddb9fa4dd201537f` | `cde4590d8fa3bd84c1e731f9e499a8b2149a6e9df7a56c193dc88a61c8aca75f` |
| 179 buses | `fe6589a8aa0dc1969ea32f992320c2bf0aaad9721d3352698c44e9d53e069849` | `9233f435b38ba7e4b6860a4994dc81bb534d170ebe035935f2e1fdc1db932c77` |

The public CIGRE MV example contains 15 buses, 17 line/transformer rows, 14 operating branches and three switched-open circuits. Its source positions are schematic coordinates. The explorer exposes a one-line and leaves its geographic coordinates empty.

## Diagram checks

Local diagrams use the physical graph distance in bus-to-bus hops. The bus limit selects the nearest buses first with source bus ID as a deterministic tiebreaker. All branches whose two endpoints appear in the selection remain visible. This includes switched-open devices and all parallel branches between visible bus pairs. The on-screen radius is a physical neighborhood, so an open connection can lead to a visible neighbor. A successful power-flow verification is a separate scenario-specific result.

```sh
python -m unittest -v GNN.tests.test_network_explorer
```
