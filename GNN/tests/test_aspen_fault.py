"""Analytical, DSS reference and native call-contract checks for the OneLiner fault desk."""
import ctypes
import json
import math
from pathlib import Path
import tempfile
from GNN.tests.desk_navigation import go_to
import unittest
from unittest.mock import Mock, patch

import numpy as np

from GNN.aeg_fault_ui import EXAMPLE
from GNN.aspen_fault import FaultSpec, solve_olx_fault
from GNN.aspen_native import run_native_job
from GNN.aspen_study import native_study, open_aspen

REMOTE = "{00000000-0000-0000-0000-000000000002}"
SOURCE = "{00000000-0000-0000-0000-000000000001}"
DATA = EXAMPLE.read_bytes()
BUNDLE = {"grid.olr": b"opaque base", "first.CHF": b"first", "second.adx": b"second"}


class PortableFaultTests(unittest.TestCase):
    def test_faults_on_machine_and_remote_bus(self):
        # 50 MVA source R'' + jX''=.01+j.10 machine pu, line .01+j.10 system pu, 100 MVA system.
        for guid, z1 in [(SOURCE, .02+.20j), (REMOTE, .03+.30j)]:
            for v, ohms in [(1., 0j), (.97, 3+2j)]:
                result = solve_olx_fault(DATA, FaultSpec(guid, "3PH", ohms.real, ohms.imag, v))
                self.assertAlmostEqual(complex(result["z1_r_pu"], result["z1_x_pu"]), z1)
                expected = v*115/math.sqrt(3)/(z1*115**2/100+ohms)
                amps = result["phase_currents"]
                for i, rotation in enumerate((0., -120., 120.)):
                    self.assertAlmostEqual(amps[i]["rms_ka"], abs(expected))
                    self.assertAlmostEqual((amps[i]["angle_deg"]-np.angle(expected, deg=True)-rotation+180)%360-180, 0.)
                self.assertEqual(result["source_units_in_island"], 1)

    def test_line_to_line_phase_angle_and_fault_impedance(self):
        result = solve_olx_fault(DATA, FaultSpec(REMOTE, "LL-BC", 2., .5))
        self.assertAlmostEqual(complex(result["z2_r_pu"], result["z2_x_pu"]), .03+.34j)
        a, b, c = result["phase_currents"]
        self.assertEqual((a["rms_ka"], a["angle_deg"]), (0., None))
        expected = -1j*115/((.06+.64j)*115**2/100+2+.5j)
        self.assertAlmostEqual(b["rms_ka"], abs(expected))
        self.assertAlmostEqual(b["angle_deg"], np.angle(expected, deg=True))
        self.assertAlmostEqual(c["angle_deg"], np.angle(-expected, deg=True))

    def test_source_and_data_refusals(self):
        cases = [(DATA.replace(b'NAME="GU_FLAG" VALUE="1"', b'NAME="GU_FLAG" VALUE="2"'), "no in-service"),
                 (DATA.replace(b'NAME="LN_FLAG" VALUE="1"', b'NAME="LN_FLAG" VALUE="2"'), "no in-service"),
                 (DATA.replace(b'NAME="GU_X2"', b'NAME="OTHER"'), "GU_X2"),
                 (DATA.replace(b'NAME="LN_G1"', b'NAME="OTHER"'), "LN_G1"),
                 (DATA.replace(b'NAME="GN_ILIMIT1" VALUE="0"', b'NAME="GN_ILIMIT1" VALUE="100"'), "current-limited"),
                 ((EXAMPLE.parent/"aspen_sample.olx").read_bytes(), "native OneLiner")]
        for data, msg in cases:
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                solve_olx_fault(data, FaultSpec(REMOTE, "LL-BC"))
        # Negative sequence is unnecessary for a balanced fault.
        solve_olx_fault(DATA.replace(b'NAME="GU_X2"', b'NAME="OTHER"'), FaultSpec(REMOTE))
        for spec in (FaultSpec(REMOTE, "1LG"), FaultSpec(REMOTE, r_ohm=-1.), FaultSpec(REMOTE, prefault_pu=math.nan)):
            with self.assertRaises(ValueError):
                solve_olx_fault(DATA, spec)

    def test_independent_dss_faultstudy(self):
        try:
            from dss import DSS
        except ImportError:
            self.skipTest("Install GNN/requirements-dss.txt for the independent DSS reference.")
        ctx = DSS.NewContext()
        self.addCleanup(setattr, ctx, "AdvancedTypes", ctx.AdvancedTypes)
        ctx.AdvancedTypes = False
        def phasors(values):
            data = np.asarray(values)
            return data if np.iscomplexobj(data) else np.ascontiguousarray(data).view(complex)
        for command in [
            "new circuit.reference basekv=115 pu=1 bus1=source",
            "edit vsource.source Z1=[2.645,26.45] Z2=[2.645,31.74] Z0=[3.305,11.90]",
            "new line.L phases=3 bus1=source bus2=remote units=km length=1 R1=1.3225 X1=13.225 R0=3.9675 X0=39.675 C1=0 C0=0",
            "solve", "set mode=faultstudy", "solve"
        ]:
            ctx.Text.Command = command
        self.assertTrue(ctx.ActiveCircuit.Solution.Converged)
        ctx.ActiveCircuit.SetActiveBus("remote")
        bus = ctx.ActiveCircuit.ActiveBus
        v = phasors(bus.Voc)
        z = phasors(bus.ZscMatrix).reshape((3, 3), order="C")
        np.testing.assert_allclose(z @ phasors(bus.Isc), v, rtol=1e-9)
        # Connect the fault directly in DSS's phase-domain port matrix; compare both phase and magnitude.
        for zf in (0j, 1+.5j):
            ll = (v[1]-v[2])/(z[1, 1]+z[2, 2]-z[1, 2]-z[2, 1]+zf)
            g = np.linalg.solve(z[1:, 1:] + zf*np.ones((2, 2)), v[1:])
            expected = {"LL-BC": [0j, ll, -ll], "1LG-A": [v[0]/(z[0, 0]+zf), 0j, 0j],
                        "2LG-BC": [0j, *g], "3PH": np.linalg.solve(z+zf*np.eye(3), v) if zf else phasors(bus.Isc)}
            for kind, amps in expected.items():
                with self.subTest(kind=kind, zf=zf):
                    found = solve_olx_fault(DATA, FaultSpec(REMOTE, kind, zf.real, zf.imag))["phase_currents"]
                    currents = [ph["rms_ka"]*np.exp(1j*np.deg2rad(ph["angle_deg"] or 0)) for ph in found]
                    np.testing.assert_allclose(currents, np.array(amps)/1000., rtol=1e-6, atol=1e-9)

    def test_ground_fault_requires_neutral_and_zero_network(self):
        for field in (b"GU_RG", b"GU_R0", b"LN_B20", b"LN_R0"):
            data = DATA.replace(b'NAME="' + field + b'"', b'NAME="OTHER"')
            with self.assertRaisesRegex(ValueError, field.decode()):
                solve_olx_fault(data, FaultSpec(REMOTE, "1LG-A"))
            solve_olx_fault(data, FaultSpec(REMOTE, "3PH"))
        case = solve_olx_fault(DATA, FaultSpec(REMOTE, "1LG-A"))
        self.assertAlmostEqual(complex(case["z0_r_pu"], case["z0_x_pu"]),
                               .05+.38j + 3*(.22+.44j)/(115**2/100))


class FileAndNativeTests(unittest.TestCase):
    def test_order_content_and_unknown_companion(self):
        doc = open_aspen({"first.CHF": b"first", "grid.olr": b"opaque base", "second.adx": b"second"}, "grid.olr")
        self.assertEqual(list(doc.files), list(BUNDLE))
        self.assertEqual([m["file"] for m in doc.manifest], list(BUNDLE))
        self.assertTrue(doc.digest != open_aspen(dict(reversed(BUNDLE.items())), "grid.olr").digest)
        self.assertIsNone(doc.inventory)
        for files, base in [({"change.adx": b"x"}, "change.adx"), ({"a.olr": b"", "x.adr": b"x"}, "a.olr"),
                            (dict(BUNDLE, **{"one.olx": DATA}), "grid.olr"),
                            (dict(BUNDLE, **{"../case.chf": b"f"}), "grid.olr"),
                            (dict(BUNDLE, **{"FIRST.chf": b"f"}), "grid.olr")]:
            with self.assertRaises(ValueError):
                open_aspen(files, base)
        identified = open_aspen(dict(BUNDLE, **{"extra.adr": b"unknown"}), "grid.olr")
        with self.assertRaisesRegex(ValueError, "ADR"):
            native_study(identified, "fault")

    def make_api(self):
        api = Mock(OLXAPI_OK=1, OLXAPI_FAILURE=0, HND_SC=99, FT_vFlag=10, TC_BUS=42)
        api.Version.return_value = "15.12"
        for attr in ("LoadDataFile", "ReadChangeFile", "Run1LPFCommand", "CloseDataFile", "PickFault", "DoFault"):
            getattr(api, attr).return_value = 1
        api.FindObj1LPF.return_value, api.EquipmentType.return_value = 16, 42
        def status(hnd, key, buf):
            self.assertEqual((hnd, key), (99, 10))
            pair = ctypes.cast(buf, ctypes.POINTER(ctypes.c_int))
            self.assertEqual(pair[0], 1)
            pair[1] = 0
            return 1
        def current(hnd, amps, angles, mode):
            self.assertEqual((hnd, mode), (99, 4))
            amps[0], angles[0] = 1234., -87.
            return 1
        api.GetData.side_effect, api.GetSCCurrent.side_effect = status, current
        api.FaultDescriptionEx.return_value = "test description and options"
        return api

    def test_native_change_order_guid_and_close(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for name, content in BUNDLE.items():
                (path / name).write_bytes(content)
            job = {"action": "fault", "base": "grid.olr", "changes": ["first.CHF", "second.adx"],
                   "bus_guid": REMOTE, "r_ohm": .1, "x_ohm": .2}
            for i, fault in enumerate(("3PH", "2LG-BC", "1LG-A", "LL-BC")):
                api = self.make_api()
                result = run_native_job(api, dict(job, connection=fault), path)
                self.assertEqual(result["phase_currents"][0], dict(phase="A", rms_ka=1.234, angle_deg=-87.))
                self.assertEqual([Path(c.args[0]).name for c in api.ReadChangeFile.call_args_list], job["changes"])
                self.assertEqual(list(api.DoFault.call_args.args[1]), [int(j==i) for j in range(4)])
                self.assertEqual(api.DoFault.call_args.args[2][0], 1.)
                self.assertEqual(sum(api.DoFault.call_args.args[2]), 1.)
                self.assertLess([c[0] for c in api.mock_calls].index("ReadChangeFile"),
                                [c[0] for c in api.mock_calls].index("FindObj1LPF"))
                api.CloseDataFile.assert_called_once()
            for field in ("ReadChangeFile", "DoFault", "GetData", "GetSCCurrent", "CloseDataFile"):
                api = self.make_api()
                getattr(api, field).side_effect = None
                getattr(api, field).return_value = 0
                with self.assertRaisesRegex(ValueError, field):
                    run_native_job(api, dict(job, connection="3PH"), path)
                api.CloseDataFile.assert_called_once()
            api = self.make_api()
            api.GetData.side_effect = None  # Vendor success without writing a converged flag
            api.GetData.return_value = 1
            with self.assertRaisesRegex(ValueError, "converged"):
                run_native_job(api, dict(job, connection="3PH"), path)
            api.GetSCCurrent.assert_not_called()

    def test_dispatch_stages_copies_and_cleans_the_working_directory(self):
        original = dict(BUNDLE)
        doc = open_aspen(original, "grid.olr")
        roots = []
        def process(argv, *, cwd, env, timeout, **kwargs):
            roots.append(cwd)
            self.assertEqual(Path(argv[-1]).name, "aspen_native.py")
            self.assertEqual(Path(env["TEMP"]), cwd)
            self.assertGreater(timeout, 0)
            job = json.loads((cwd / "request.json").read_bytes())
            self.assertEqual((cwd / job["base"]).read_bytes(), original[doc.filename])
            self.assertEqual([(cwd / name).read_bytes() for name in job["changes"]], [b"first", b"second"])
            (cwd / "working.olx").write_bytes(DATA)
            (cwd / "result.json").write_text('{"version": "15.12"}', encoding="utf-8")
            return Mock(returncode=0)
        with patch("GNN.aspen_study.native_python", return_value=Path("vendor-python")), \
             patch("GNN.aspen_study.subprocess.run", side_effect=process):
            report, exported = native_study(doc, "inspect")
        self.assertEqual(exported, DATA)
        self.assertEqual([m["file"] for m in report["inputs"]], list(original))
        self.assertFalse(roots[0].exists())
        self.assertEqual(original, BUNDLE)

    def test_ui_solves_and_hides_stale_result(self):
        from GNN.tests.test_aeg_workbench import open_workspace
        app = open_workspace(60)
        go_to(app, "Short circuit")
        self.assertFalse(app.exception)
        app.button(key="aeg_fault_example_run").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "1.66517 kA")
        app.number_input(key="aeg_fault_example_r").set_value(1.).run()
        self.assertFalse(app.metric)


if __name__ == "__main__":
    unittest.main()
