"""The FDE and subsystem DFT page with PyFock replaced by fakes."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from dft_options import EMBEDDING_EXAMPLES
from embedding_workflow import build_embedding_script, detect_fragments, parse

PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "1_FDE_and_Subsystem_DFT.py")  # AppTest resolves relative paths against tests/


def fake_embedding(settings):
    fde = settings["method"] == "FDE"
    energies = {"total": -228.1, "kinetic": 227.0, "coulomb": 120.0, "xc_nonadditive": -0.004, "kinetic_nonadditive": 0.006,
                "nuclear_repulsion": 80.0}
    energies.update({"nuclear_attraction": -600.0, "xc_active": -9.0, "xc_env": -18.0, "embedding_potential_expectation": -1.2}
                    if fde else {"nuclear_attraction_and_ecp": -600.0, "xc": -27.0})
    outcome = {"settings": dict(settings), "energy": -228.1, "elapsed": 0.5, "basis_functions": 21, "converged": True,
               "energies": energies, "harris_energy": -228.105 if settings["harris_step"] else None, "timings": {}}
    if fde:
        outcome.update(fat_energies=[-228.09, -228.1], fat_converged=True, embedding_potential=np.eye(7) * -0.1,
                       embedding_potential_npz=b"npz", active_orbital_energies=[-18.0, -0.9, -0.4], electrons_active=10.0)
    else:
        outcome.update(iterations=6, scf_energies=[-228.0, -228.09, -228.1], nsub=len(settings["subsystems"]))
    return outcome


class EmbeddingPageTest(unittest.TestCase):
    def test_fragments_of_the_examples(self):
        self.assertEqual(detect_fragments(parse(EMBEDDING_EXAMPLES["Water dimer"])), [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(len(detect_fragments(parse(EMBEDDING_EXAMPLES["Water hexamer"]))), 6)

    def test_fde_then_sdft_with_kohn_sham_reference(self):
        with patch("embedding_workflow.run_embedding", side_effect=fake_embedding) as embed, \
             patch("embedding_workflow.run_kohn_sham_reference", return_value={"energy": -228.11, "elapsed": 1.0, "converged": True, "iterations": 9}) as ks:
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(app.exception)
            app.number_input(key="em_fat").set_value(1).run()
            next(b for b in app.button if b.label == "Run FDE").click().run()
            self.assertFalse(app.exception, app.exception)
            sent = embed.call_args[0][0]
            self.assertEqual((sent["method"], sent["active_atoms"], sent["fat_cycles"]), ("FDE", [0, 1, 2], 1))
            self.assertTrue(sent["use_sao_basis"] and sent["density_fitting"])  # the defaults
            self.assertEqual(ks.call_count, 1)
            self.assertTrue(any(m.label == "FDE − KS" for m in app.metric))
            self.assertTrue(any(b.label == "Embedding potential (NumPy .npz)" for b in app.get("download_button")))
            script = next(c for c in app.code if "from pyfock import" in c.value).value
            compile(script, "<download>", "exec")
            self.assertIn("FDE(mol, basis, active_atoms=[0, 1, 2]", script)

            app.radio(key="em_method").set_value("sDFT").run()
            self.assertNotIn("em_result", app.session_state)
            app.checkbox(key="em_harris").check().run()
            next(b for b in app.button if b.label == "Run sDFT").click().run()
            self.assertFalse(app.exception)
            sent = embed.call_args[0][0]
            self.assertEqual(sent["subsystems"], [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
            self.assertTrue(sent["harris_step"])
            self.assertTrue(any(m.label == "Harris energy" for m in app.metric))

    def test_density_fitting_switch_and_auxiliary_basis(self):
        with patch("embedding_workflow.run_embedding", side_effect=fake_embedding) as embed, \
             patch("embedding_workflow.run_kohn_sham_reference", return_value={"energy": -228.11, "elapsed": 1.0, "converged": True, "iterations": 9}):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertEqual(app.radio(key="em_ao").value, "SAO")
            app.selectbox(key="em_xc").set_value("R2SCAN0").run()
            self.assertEqual(app.session_state.em_aux, "def2-universal-jkfit")
            app.toggle(key="em_df").set_value(False).run()
            self.assertTrue(app.text_input(key="em_aux").disabled)
            next(b for b in app.button if b.label == "Run FDE").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertFalse(embed.call_args[0][0]["density_fitting"])
            script = next(c for c in app.code if "from pyfock import" in c.value).value
            compile(script, "<download>", "exec")
            self.assertIn("fde.isDF = False", script)

    def test_all_fragments_active_is_refused(self):
        app = AppTest.from_file(PAGE).run(timeout=60)
        app.multiselect(key="em_active").set_value([0, 1, 2]).run()
        self.assertTrue(next(b for b in app.button if b.label == "Run FDE").disabled)
        self.assertTrue(any("environment" in w.value for w in app.warning))

    def test_scripts_compile(self):
        xyz = EMBEDDING_EXAMPLES["Water trimer"]
        fragments = detect_fragments(parse(xyz))
        for method in ("FDE", "sDFT"):
            for gpu in (False, True):
                for reference in (False, True):
                    settings = dict(xyz_content=xyz, method=method, active_atoms=fragments[0], subsystems=fragments, xc="PBE0",
                                    xc_env="PBE" if method == "FDE" else None, kedf="LC94", basis_set="sto-3g",
                                    auxbasis="def2-universal-jfit", grid_level=3, conv_crit=1e-6, max_iterations=50, fat_cycles=2,
                                    basis_expansion="monomolecular", harris_step=False, use_sao_basis=False, ncores=1)
                    script = build_embedding_script(settings, use_gpu=gpu, with_reference=reference)
                    compile(script, "<download>", "exec")
                    self.assertEqual("use_gpu=True" in script, gpu)


if __name__ == "__main__":
    unittest.main()
