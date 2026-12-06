# License-free linear circuit EMT

AEGLab solves the instantaneous electrical response of a grounded network of linear resistors, inductors, capacitors and independent current/voltage sources. Choose **Stability & EMT → Free EMT → Run free EMT** for the included series RLC energization. Upload an electrically specified SPICE subset netlist to study a different topology. The source case, component values and waveform units are explicit. This CPU path uses the existing NumPy and SciPy installation and requires no external executable, PSCAD license or GPU. [Example circuit](demo/emt/series_energization.cir)

## Inputs and outputs

The plain-text UTF-8 file has a title on the first line, an element per line, exactly one `.tran timestep stop_time` record and a final `.end`. Full-line `*` comments are accepted. Connect each element to two named nodes. Node `0` is the voltage reference. Device IDs are unique, and node names and IDs compare case-insensitively. The initial operating point must have a unique DC solution with inductors shorted and capacitors open.

| Element | Netlist example | Meaning |
| --- | --- | --- |
| R, L, C | `L1 winding bank 10m` | Inductance in H, resistance in Ω, capacitance in F. All three require positive values. |
| DC source | `I1 0 bus DC 2m` | 2 mA flows from node 0 to bus. A voltage source sets first-terminal voltage minus second-terminal voltage. |
| Piecewise-linear source | `V1 a 0 PWL(0 0 0.5m 0 0.55m 1000)` | 0 V until 0.5 ms, then a linear rise to 1,000 V at 0.55 ms, held afterwards. Time/value pairs start at zero time and increase strictly in time. |
| Sinusoidal source | `V1 a 0 SIN(0 100 60)` | Instantaneous peak 100 V at 60 Hz. Optional additional numbers specify delay (s), exponential damping (1/s) and phase (degrees), in that order. |
| Timing | `.tran 10u 10m` | Maximum primary timestep 10 µs, 10 ms total. Output uses a second solve at half the primary step. |

Numeric literals accept decimal/exponential notation and the SPICE scale suffixes `f p n u m k meg g t`. Uppercase `M` is milli and `MEG` is mega. The interactive limit is 128 KiB, 64 nonreference nodes, 128 elements and 10,000 primary steps including source breakpoints. The engine assembles the full supported circuit on each run. Other components and unsupported netlist directives produce an input error.

The charts and CSV contain instantaneous node voltages in volts and element currents in amperes directed from first to second terminal. The JSON report records source and engine SHA-256, UTC execution time, SciPy version, initial conditions, both timesteps, maximum change between runs, maximum nodal current imbalance and electromagnetic energy balance. Peak values are sampled extrema. The two-grid difference measures sensitivity to step size. Further refinement is appropriate for fast modes and stiff circuits.

## Method and validation

The state contains nonreference node voltages, inductor currents and voltage-source currents. Kirchhoff's laws and the passive element constitutive equations form `D dx/dt + G x = b(t)`. The simulator solves this system with SciPy sparse LU. Most circuits use implicit trapezoidal integration. A loop of capacitors and ideal voltage sources, or a cutset of inductors and ideal current sources, can impose a stored quantity directly. For those topologies the solver uses BDF2, restarting with a backward Euler step at source breakpoints. This avoids alternating artificial current or voltage at PWL slope changes. Samples at a corner show the incoming value. Each PWL breakpoint and each in-range sinusoidal delay is an exact grid boundary. The finer grid contains all primary observation times. The energy check uses trapezoidal midpoint power, resistor losses and changes in capacitor/inductor energy. [Nodal analysis and RLC companion models](https://dpsim.fein-aachen.org/docs/concepts/nodal-analysis/)

The bundled series circuit has 4 Ω, 10 mH and 10 µF. A 1 kV source rises linearly over 50 µs beginning at 0.5 ms. For this exact circuit the app calculates an independent closed-form underdamped response by integrating its unit-step response over the finite source ramp. Across 2,001 samples on the 5 µs output grid, the maximum absolute capacitor-voltage error was 0.121 V and the maximum absolute inductor-current error was 0.00383 A. A separate regression checks a sinusoidal RL energization against its analytical solution. [Solver](aeg_rlc.py) · [Regression tests](tests/test_aeg_free_emt.py)

## Other EMT engines and PSCAD projects

The free AEGLab workflow takes its electrical connectivity, component values and sources from the supplied netlist. A native PSCAD project also carries component definitions, controls, initialization and possibly external compiled code. AEGLab's PSCAD editor preserves those files. Running the original native model uses the configured Windows PSCAD/EMTDC installation and its automation-capable license. In an inspected PSCAD 5.1 RLC project, the XML instances referenced the external master library. The file provided drawing origins, orientations and wire vertices. The source instance recorded multiple impedance options and control settings. A verified translation also needs the resolved pin map, source conventions and active component equations. The app therefore requires a separately specified circuit for its free solver. Validate an equivalent against an independent native response before using it in a study.

DPsim is an open-source power-system simulator with EMT models and a CIM/CGMES interface. It is a separate tool from AEGLab's linear netlist engine. PSCAD also provides a Free Edition through a MyCentre certificate. The documented v5.1.0 free-edition limits include 15 electrical nodes and exclude the Python Automation UI/Library. [DPsim](https://github.com/sogno-platform/dpsim) · [PSCAD Free Edition](https://www.pscad.com/software/pscad/free-edition) · [PSCAD v5.1.0, §§3.2–3.3](https://www.pscad.com/knowledge-base/download/Getting%20Started%20PSCAD%20v5-1-0.pdf#page=4)
