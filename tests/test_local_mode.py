"""Hosted app versus a local run: limits, and the core count chosen in the sidebar."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import deployment
from calculation_workflow import build_input_script
from test_home import fake_scf

PAGE = str(Path(__file__).resolve().parents[1] / "Home.py")  # AppTest resolves relative paths against tests/


def local():
    return patch.dict(os.environ, {"PYFOCK_GUI_MODE": "local"})


class DeploymentTest(unittest.TestCase):
    def test_limits(self):
        self.assertTrue(deployment.hosted())  # tests run as the hosted app (conftest.py)
        self.assertEqual(deployment.limit("basis_functions"), 120)
        with self.assertRaisesRegex(ValueError, "121 basis functions; the hosted app allows 120"):
            deployment.check_size(121)
        deployment.check_size(120)
        self.assertEqual(deployment.cores(), 1)
        with local():
            self.assertFalse(deployment.hosted())
            self.assertIsNone(deployment.limit("basis_functions"))
            deployment.check_size(100000)
            deployment.check_size(5000, "pubchem_atoms", "atoms")

    def test_detection_override(self):
        with patch.dict(os.environ, {"PYFOCK_GUI_MODE": "hosted"}), \
             patch("deployment._detected_hosted", return_value=False):
            self.assertTrue(deployment.hosted())
        with local(), patch("deployment._detected_hosted", return_value=True):
            self.assertFalse(deployment.hosted())
        with patch.dict(os.environ, {"PYFOCK_GUI_MODE": ""}):
            with patch("deployment._detected_hosted", return_value=True):
                self.assertTrue(deployment.hosted())
            with patch("deployment._detected_hosted", return_value=False):
                self.assertFalse(deployment.hosted())

    def test_cores_stay_within_numba_threads(self):
        with patch.dict(os.environ, {"NUMBA_NUM_THREADS": "3"}):
            self.assertEqual(deployment.max_cores(), 3)
            self.assertLessEqual(deployment.default_cores(), 3)


class HomeModesTest(unittest.TestCase):
    def slider(self, app, label):
        return next((s for s in app.slider if s.label == label), None)

    def test_hosted_app_keeps_its_limits(self):
        app = AppTest.from_file(PAGE).run(timeout=60)
        self.assertIsNone(self.slider(app, "CPU cores"))
        self.assertEqual((app.session_state.ds_xc, app.session_state.ds_basis), ("LDA", "sto-3g"))
        self.assertTrue(any("pip install pyfock-gui" in c.value for c in app.sidebar.code))
        self.assertEqual(next(n for n in app.number_input if n.label == "Max iterations").max, 50)
        next(r for r in app.radio if r.label == "Task").set_value("Optimize geometry").run()
        cycles = next(n for n in app.number_input if n.label == "Max cycles")
        self.assertEqual((cycles.value, cycles.max), (10, 10))

    def test_local_run_has_no_limits_and_a_core_choice(self):
        import tempfile
        from test_projects import local_session
        with tempfile.TemporaryDirectory() as folder, local_session(folder), \
             patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("deployment.max_cores", return_value=8), patch("deployment.default_cores", return_value=4):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(app.exception)
            cores = self.slider(app, "CPU cores")
            self.assertEqual((cores.value, cores.max), (4, 8))
            self.assertEqual((app.session_state.ds_xc, app.session_state.ds_basis), ("B3LYP", "def2-TZVP"))
            self.assertFalse(any("pip install pyfock-gui" in c.value for c in app.sidebar.code))  # it is installed already
            self.assertTrue(unlimited(next(n for n in app.number_input if n.label == "Max iterations").max))

            cores.set_value(6).run()
            next(b for b in app.button if b.label == "Run SCF").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(scf.call_args[0][0]["ncores"], 6)
            run = next(Path(folder, "projects", "Scratch", "runs").iterdir())
            self.assertIn("ncores = 6", (run / "input.py").read_text())  # the run's own script
            self.assertEqual(self.slider(app, "Cube resolution (points per axis)").max, 120)

            # A different core count does not change the result: the saved run is still shown
            self.slider(app, "CPU cores").set_value(2).run()
            self.assertTrue(any(m.label == "Total energy" for m in app.metric))
            self.assertEqual(scf.call_count, 1)

            next(r for r in app.radio if r.label == "Task").set_value("Optimize geometry").run()
            cycles = next(n for n in app.number_input if n.label == "Max cycles")
            self.assertEqual(cycles.value, deployment.LOCAL_OPTIMIZATION_CYCLES)
            self.assertTrue(unlimited(cycles.max))


def unlimited(maximum):
    # Streamlit reports a number input without a maximum as None (newer) or a huge number (older).
    return maximum is None or maximum > 10 ** 6


if __name__ == "__main__":
    unittest.main()
