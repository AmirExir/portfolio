# AEGLab Python desktop

With the project virtual environment active and Terminal in the `GNN` folder, run:

```sh
python aeg_tk.py
```

The desktop opens a three-bus teaching case. Files and calculations stay on the host running Python. On macOS you can also double-click [Open AEGLab Desktop.command](Open%20AEGLab%20Desktop.command). From the portfolio root, these commands open and solve the teaching case or load a case file:

```sh
.venv/bin/python -m GNN.aeg_tk --solve
.venv/bin/python -m GNN.aeg_tk GNN/demo/psse/three_bus.raw
```

Use the project environment with [GNN/requirements.txt](requirements.txt) installed. The native interface uses Python's Tk binding. Run `python -m tkinter` with the same interpreter to check its native window support. On macOS a Homebrew Python installation uses the `python-tk` package for its Python minor version. On Linux install the distribution's matching Tk binding and use a graphical session. The web application uses [its own launcher](Open%20AEGLab.command).

**Help → Desktop instructions** opens this file locally. **Help → Study and file guide** opens the complete web reference.

## Windows desktop and CUDA

To download the tested package, open a successful **AEGLab Windows** run on GitHub, sign in and select **AEGLab-Windows-source** under **Artifacts**. Extract the downloaded archive, then extract **AEGLab-Windows.zip** inside it. The resulting **AEGLab** folder contains the application and bundled public cases. GitHub retains these downloads for seven days. From a Git checkout you can also run `python scripts/package_aeglab_windows.py AEGLab-Windows.zip` to build the package from the current commit. [Windows builds](https://github.com/AmirExir/portfolio/actions/workflows/aeglab-windows.yml)

Extract the Windows source package or open the repository on a Windows x64 PC. Install 64-bit CPython 3.12 with the **py launcher**, **pip** and **Tcl/Tk** components. CUDA also requires a compatible NVIDIA graphics card and driver. The setup installs PyTorch 2.8.0 with its CUDA 12.8 runtime or its CPU build. [Python for Windows](https://docs.python.org/3.12/using/windows.html#the-full-installer) · [PyTorch 2.8 Windows builds](https://pytorch.org/get-started/previous-versions/#v280)

1. Open the `GNN` folder and double-click **Set up AEGLab.cmd**. Enter `cuda` or `cpu`. Setup downloads the dependencies into `GNN\.venv-windows` and verifies a bundled GNN on the selected device. You can rerun setup after an interrupted download or to change devices.
2. Double-click **Open AEGLab Desktop.cmd** for the native window. Double-click **Open AEGLab Browser.cmd** for local Streamlit. In Streamlit choose **Steady state → Interconnection**. Close its terminal or press Ctrl+C there to stop the local server.
3. In the native window, open **File → Public library → ACTIVSg2000 synthetic Texas → Interconnection → Synthetic Texas year**. Click **Screen voltage with GNN** and select **NVIDIA CUDA** when using the CUDA build. Choose an hour and **Verify selected state with AC** to calculate an independent CPU power flow. The GPU runs the GNN screening, and pandapower runs the AC verification.

From PowerShell in the `GNN` folder, the corresponding setup and desktop commands are

```powershell
& '.\Set up AEGLab.cmd' cuda
.\.venv-windows\Scripts\python.exe aeg_tk.py
```

If CUDA verification fails, run `nvidia-smi` to check whether the graphics driver sees the card. From the directory containing `GNN`, repeat the model check with `.\GNN\.venv-windows\Scripts\python.exe -m GNN.gnn_runtime_check --device cuda`. Its output identifies the device and compares the requested backend with a CPU reference. [Windows CUDA installation and driver checks](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-microsoft-windows/index.html)

## Open, inspect and save a network

1. Choose **Open case** for an eligible PTI revision 32/33 RAW, PSLF EPC, MATPOWER M, qualified PowerWorld AUX or a previously saved AEGLab working case. **File → Public library** lists the bundled examples.
2. Search the complete inventory by source ID, name or terminal. Double-click the equipment row or its symbol on the one-line. The stable source ID and terminals identify the equipment. **Properties** and the Return key also open the selected row. **Bus view** redraws neighboring connections.
3. Edit supported properties for the equipment class. For a consuming load, enter MW and Mvar, or select **Power factor** and specify a lagging or leading power factor. Generator output limits are capability bounds. **Apply to working case** records one reversible transaction and clears previous electrical results.
4. Select **Run AC power flow**. **AC results** displays bus voltages and both terminal flows. The drawing has independent toggles for voltage, thermal loading, and signed MW and Mvar at each circuit's source “from” terminal. Select a calculated report to display its operating state.
5. Use **Save As** to write a new `.aegcase` and **Export result JSON** to save the selected study with its assumptions and input identity. Reopen the working case and run AC again to reproduce the edited inputs. These exports require a new filename. Original cases remain available for comparison.

The drawing uses schematic coordinates. It shows per-equipment labels and devices for neighborhoods up to 35 buses. For views exceeding 600 buses, select an equipment row and choose **Bus view**. The paged inventory and the solver cover the whole loaded case.

## Contingencies

Choose one or more working circuits, or use **Open CON or CSV** for named outage definitions matching the AC base. Each selection gets an independent AC solution. Use the report selector in **AC results** to compare the base and each outage. The input reader and network-size study limits are shared with the web app.

## Large-load interconnection

Choose **Study → Interconnection planning** or **Interconnection** on the toolbar. In the opening three-bus case, select bus **330**, **40 MW**, **0.95 lagging** and outage **line:101:205:A**. Run the example profile. Select hour 4 in the result table to inspect the transformer and parallel line, then compare the requested and AC-verified MW on the timeline. The study runs in the background and can be cancelled. Use the JSON and CSV controls to save the results. [Hourly inputs, alternatives and GNN coverage](AEGLAB_HELP.md#interconnection)

For GPU screening, open **File → Public library → ACTIVSg2000 synthetic Texas**, then **Interconnection → Synthetic Texas year → Screen voltage with GNN**. Select an available GPU. Choose an hour under **Voltage GNN candidates** and **Verify selected state with AC**. Open **Hourly network** to inspect the results on the geographic atlas.

Choose **Fixed generation** or **Share MW by headroom** before screening. In **Voltage GNN candidates**, set **Sample hours** and **Seed**, then choose **Verify sample with AC**. Save the sample JSON before changing dispatch. The previous results clear when inputs change. [Compare dispatch scenarios on matching hours and outages](AEGLAB_HELP.md#interconnection)

## Dynamics

The window initially shows the teaching RAW/DYR pair. **Open study files** selects the dynamics network and machine/control models explicitly. **Read IDV or PY event** imports the supported numerical run, apply, clear and recovery sequence from a PSS®E response file or literal Python calls. The reader inspects the statements as data and never executes the selected file. The form displays bus, absolute application and clearing times, run horizon and fault impedance on the network base. Native project scripts or DLLs require their vendor environment. A configured ANDES worker runs the original pair and event and returns bus and machine channels. Working AC edits require a corresponding updated RAW and matching DYR to study the revised initial model. [Dynamic solver setup](AEGLAB.md#stability-and-emt)

The Mac launcher detects a configured repository `.venv-andes` environment. When launching the Python module directly, set `AEGLAB_ANDES_PYTHON` to the ANDES interpreter and, if applicable, `AEGLAB_ANDES_PYCODE` to its generated model directory. The [dynamic setup instructions](AEGLAB.md) specify the tested version and configuration.

## EMT

Open a supported `.cir` or `.net` and inspect its components, terminals and source waveforms. Run the circuit as supplied or apply an additive pulse to a supported independent source. The offset is in volts for a voltage source and amperes for a current source. Both edges use the specified ramp duration. Select a voltage or current channel under **Waveforms**. The simulation uses the shared linear RLC engine. Native PSCAD workspace inspection and the configured licensed runner are available in Streamlit's EMT workspace. [Supported components and units](FREE_EMT.md)

## Short circuit

Open a supported full ASPEN v15 OLX, select the fault bus and specify three-phase, B–C, A–ground or B–C–ground. Set prefault voltage in pu and impedance in ohms. Run on the intact network or select a supported pre-fault line outage. **Read fault file** loads single-bus entries from a matching ASPEN FLT. Choose a named event, inspect its settings and run. The report gives phase currents in primary RMS kA and angles in degrees. OLR and OneLiner change files use the separately configured Windows vendor workflow. [Supported sequence model and assumptions](ASPEN_CASES.md)

## Graph learning

Choose **File → Public library** and open the Oberrhein or CIGRE medium-voltage feeder. Open **Graph learning**, select voltage or thermal loading, choose an available device and run. The table joins GNN predictions and independent AC values for the same working dispatch. Each JSON report names its checkpoint, device, source and units. Unqualified topology or equipment changes disable inference and explain the mismatch.

## Desktop architecture and validation

Both interfaces call the same Workspace, source importers, GNN checkpoints and engineering engines. The native Tk process uses one background study job at a time while its controls reserve the working case. Dynamics runs in the configured isolated ANDES interpreter. Each specialist window displays and validates its own study model.

Run the local case tests with `python -m unittest GNN.tests.test_aeg_tk`. For the widget regressions on a graphical workstation run `AEGLAB_TEST_TK=1 python -m unittest GNN.tests.test_aeg_tk -v`. Tests cover an actual drawing double-click, saved edits, file identity, EMT waveform invalidation, FLT selection and timed IDV and Python event inputs. [Software and study file guide](AEGLAB_HELP.md)
