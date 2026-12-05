# Case formats and operating-point seeds

## Which case does the GNN solve?

The Streamlit transmission voltage screen loads the public synthetic ACTIVSg2000 case from MATPOWER 8.1. It verifies the file hash, converts the case to pandapower, and solves an intact AC reference. The GNN then scores the proposed operating point. **Verify against AC power flow** runs an additional Newton–Raphson solve on that proposal so you can inspect predicted and observed violations side by side. The public screen has no arbitrary PSS/E or PSCAD case uploader. A new grid needs its own reference solutions and held-out evaluation. [Transmission predictor](predict_activs.py) · [Case reader](activs_source.py)

## What does seed 12345 do?

`12345` is the default number used to generate a repeatable scenario. In the transmission voltage screen, the seed and scenario index together determine the load multiplier, local load adjustments, resulting generator redispatch and candidate line opening. Changing the seed or index samples a different operating point with the same trained model.

For seed **12345** and index **0**, the global load multiplier is **0.9454672** before individual load adjustments. Comparing **intact** with **line-open** keeps the load and dispatch schedule fixed. The latter opens source branch row **1493** (MATPOWER, counting from 1), between buses **5375** and **5346**. Reproducing this example requires the same case and scenario-generator version. [Scenario generator](activs_source.py)

## Which files can the engines read?

| File | Available route |
| --- | --- |
| PSS/E `.raw` | ANDES 2.0.0 has explicit readers for RAW revisions 32, 33 and 34. Other revisions fall back to its v33 reader with a warning. Its importer covers a subset of equipment and controls. The pandapower 3.2.1 converters listed upstream include MATPOWER/PYPOWER and CGMES. A native PSS/E reader is absent from this installation. [ANDES reader](https://github.com/CURENT/andes/blob/v2.0.0/andes/io/psse.py) · [pandapower converters](https://pandapower.readthedocs.io/en/v3.2.1/converter.html) |
| PSS/E `.dyr` and user-model `.dll` | ANDES can pair a RAW with supported dynamics records from its matching DYR. Unsupported DYR models can be skipped with a warning. A compiled PSS/E user-model DLL requires a compatible PSS/E environment or a separately implemented and validated equivalent for ANDES. [ANDES RAW/DYR example](https://docs.andes.app/en/v2.0.0/tutorials/05-data-and-formats.html#loading-pss-e-files) · [Model mappings](https://github.com/CURENT/andes/blob/v2.0.0/andes/io/psse-dyr.yaml) |
| PSS/E `.sav` and `.rawx` | Neither is a native input to the pinned ANDES reader or the transmission screen. Use a compatible PSS/E installation to export a supported RAW revision. This repository also includes a separate Windows wrapper that loads a copy of a SAV in licensed PSS/E, runs FNSL and checks convergence. [ANDES format dispatcher](https://docs.andes.app/en/v2.0.0/_modules/andes/io.html) · [SAV validator](../psse_validate_case.py) |
| PSCAD `.pscx`, `.pslx`, `.pswx` | The case, library and workspace belong to PSCAD. Run the EMT model with its dependencies in PSCAD/EMTDC. None of the project's three solvers executes these projects. Exported channels can provide an external comparison when event timing, units, and phase/RMS conventions match. [PSCAD file and library guide](https://www.pscad.com/webhelp-v502-ol/PSCAD/Migrating_from_Older_Versions/Importing_X4_Projects_to_V5.htm) |
| OpenDSS `.dss` | The project's unbalanced feeder workflow uses DSS-Python and pinned OpenDSS input files. [Feeder study](UNBALANCED_FEEDER.md) · [DSS-Python example](https://dss-extensions.org/DSS-Python/examples/GettingStarted.html) |

Before using a converted engineering case, reconcile source bus numbers, parallel circuit and machine IDs, statuses, equipment counts, taps and phase shifts, control modes, and normal/emergency ratings. Compare bus voltage magnitudes and angles, terminal MW/Mvar and slack output against the native solved case. For dynamics, also compare the model inventory, initialization and responses to the same disturbance. Preserve any omitted devices or model warnings in the study record.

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
