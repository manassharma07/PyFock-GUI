import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from test_mol_viewer import synthetic_cube

PAGE = "pages/0_DFT_Studio.py"


def fake_scf(settings):
    dft = SimpleNamespace(
        converged=True, niter=3, Kinetic_energy=75.0, Nuc_energy=-198.0, J_energy=46.0, XC_energy=-8.9,
        Nuclear_repulsion_energy=9.1, mo_occupations=np.array([2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0]),
        mo_energies=np.array([-18.6, -0.9, -0.45, -0.3, -0.24, 0.05, 0.2]), scf_energies=[-76.0, -76.3, -76.35],
        xc=settings["xc_functional"], exx_coef=0.25 if settings["xc_functional"] in ("PBE0", "B3LYP") else 0.0, isDF=True,
    )
    return dict(settings=dict(settings), dft=dft, mol=None, basis=SimpleNamespace(bfs_nao=7), dmat=np.eye(7),
                energy=-76.35, elapsed=0.02, actions=[], cubes={}, forces=None, dipole=None, comparison=None, log="SCF done")


class DftStudioTest(unittest.TestCase):
    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def test_full_workflow_in_one_view(self):
        cube_text, _ = synthetic_cube()
        with patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("calculation_workflow.calculate_dipole", return_value=np.array([0.0, 0.0, 0.7])) as dipole, \
             patch("calculation_workflow.calculate_forces", return_value=np.array([[0.0, 0.0, 0.02], [0.0, 0.01, -0.01], [0.0, -0.01, -0.01]])) as forces, \
             patch("calculation_workflow.generate_cube", return_value=cube_text) as cube, \
             patch("calculation_workflow.compare_energy", return_value={"energy": -76.3500004, "converged": True}) as pyscf:
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(app.exception)
            next(p for p in app.button_group if p.label == "Also compute after the SCF").set_value(["Dipole", "HOMO & LUMO"]).run()
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(scf.call_count, 1)
            self.assertEqual(dipole.call_count, 1)
            self.assertEqual(cube.call_count, 2)  # HOMO and LUMO
            result = app.session_state.ds_result
            self.assertEqual(result["cube_order"], [(4, 40), (5, 40)])
            self.assertEqual(result["focus"], [5, 40])

            self.button(app, "Compute forces").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(forces.call_count, 1)
            self.button(app, "Compare with PySCF").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(pyscf.call_count, 1)
            self.button(app, "Density").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(cube.call_count, 3)
            self.button(app, "HOMO & LUMO").click().run()  # already generated: no new cube files
            self.assertEqual(cube.call_count, 3)
            self.assertEqual(scf.call_count, 1)

            kinds = [a["kind"] for a in app.session_state.ds_result["actions"]]
            self.assertEqual(sorted(set(kinds)), ["comparison", "cube", "dipole", "forces"])
            history = app.session_state.ds_history
            self.assertEqual(len(history), 1)
            self.assertIsNotNone(history[0]["|μ| (D)"])
            self.assertIsNotNone(history[0]["max |F| (Ha/Bohr)"])

            next(w for w in app.selectbox if w.label == "Basis set").set_value("6-31G").run()
            self.assertFalse(app.exception)
            self.assertNotIn("ds_result", app.session_state)
            self.assertEqual(len(app.session_state.ds_history), 1)

    def test_failed_scf_shows_error_and_log(self):
        def broken(settings):
            print("partial output")
            raise ValueError("This system has 130 basis functions; the hosted limit is 120.")
        with patch("calculation_workflow.run_scf", side_effect=broken):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("hosted limit is 120" in e.value for e in app.error))
            self.assertNotIn("ds_result", app.session_state)

    def test_hybrid_skips_forces(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf), \
             patch("calculation_workflow.calculate_forces") as forces:
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(w for w in app.selectbox if w.label == "Functional").set_value("PBE0").run()
            next(p for p in app.button_group if p.label == "Also compute after the SCF").set_value(["Forces"]).run()
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception)
            forces.assert_not_called()
            self.assertTrue(self.button(app, "Compute forces").disabled)


if __name__ == "__main__":
    unittest.main()
