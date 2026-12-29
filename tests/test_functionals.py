"""The functional lists against PyFock and PySCF, and calculations with and without density fitting (real PyFock runs)."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import calculation_workflow as workflow
import projects
from dft_options import (
    D3_DAMPING, D3_DAMPING_LABELS, EMBEDDING_EXAMPLES, EMBEDDING_FUNCTIONALS, EXAMPLE_MOLECULES, FUNCTIONAL_INFO,
    GRID_RESPONSE_FUNCTIONALS, PYSCF_XC_FUNCTIONALS, XC_FUNCTIONALS, d3_method, default_auxbasis, has_nonlocal_correlation,
)
from embedding_workflow import build_embedding_script, detect_fragments, parse, run_embedding
from geometry_optimization import build_reproduction_script, calculator_options, run_optimization


def settings(xc="PBE", fitted=True, **changes):
    return {**dict(xyz_content=EXAMPLE_MOLECULES["Water"], basis_set="sto-3g", auxbasis=default_auxbasis(xc), density_fitting=fitted,
                   xc_functional=xc, grid_level=3, initial_guess="sano", conv_crit=1e-7, max_iterations=30, ncores=2,
                   use_sao_basis=True, dispersion=None), **changes}


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def run_script(script):
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run([sys.executable, "-c", script], cwd=folder, capture_output=True, text=True, timeout=300, env=dict(os.environ))
    if done.returncode:
        raise AssertionError(done.stderr[-2000:])
    return done.stdout


class OptionListTest(unittest.TestCase):
    def test_every_functional_is_described_and_known_to_pyfock(self):
        from pyfock import XC
        from pyfock.DFT import default_auxbasis_name
        self.assertEqual(set(XC_FUNCTIONALS), set(FUNCTIONAL_INFO))
        for name, value in XC_FUNCTIONALS.items():
            with self.subTest(name):
                if workflow.functional_needs(name) is None:
                    self.assertEqual(default_auxbasis(name), default_auxbasis_name(value))
                if isinstance(value, str) and name not in ("HF", "Skala-1.1"):
                    ids = XC.resolve_functional(value)
                    self.assertEqual(has_nonlocal_correlation(name), XC.get_nonlocal_correlation(ids) is not None)
                    if name in PYSCF_XC_FUNCTIONALS and name not in ("B3LYP", "PBE0"):
                        self.assertEqual(PYSCF_XC_FUNCTIONALS[name], ",".join(str(i) for i in ids))

    def test_d3_is_offered_only_where_it_does_not_count_dispersion_twice(self):
        self.assertLessEqual(set(D3_DAMPING), set(XC_FUNCTIONALS))
        for name, choices in D3_DAMPING.items():
            self.assertTrue(set(choices) <= set(D3_DAMPING_LABELS) and choices)
            self.assertFalse(has_nonlocal_correlation(name))
        self.assertEqual((d3_method("wB97X-D3"), d3_method("PBE0"), d3_method("CAM-B3LYP")), ("wb97x", "pbe0", "cam-b3lyp"))

    def test_embedding_offers_what_pyfock_embeds(self):
        for name in ("PBE", "SCAN", "M06L", "PBE0", "R2SCAN50"):
            self.assertIn(name, EMBEDDING_FUNCTIONALS)
        for name in ("HF", "CAM-B3LYP", "HSE06", "wB97X-V", "VV10", "REVTPSS", "Skala-1.1"):
            self.assertNotIn(name, EMBEDDING_FUNCTIONALS)

    def test_functionals_whose_library_is_missing(self):
        with patch("importlib.util.find_spec", return_value=None), patch.dict(os.environ):
            os.environ.pop("SKALA_LOCAL_MODEL_PATH", None)
            self.assertIn("pylibxc", workflow.functional_needs("HSE06"))
            self.assertIn("PyTorch", workflow.functional_needs("Skala-1.1"))
            self.assertIsNone(workflow.functional_needs("wB97M-V"))

    @unittest.skipIf(workflow.functional_needs("HSE06"), "pylibxc is not installed")
    def test_functionals_pyfock_cannot_read_from_this_pylibxc(self):
        workflow._pyfock_reads_exact_exchange.cache_clear()
        self.addCleanup(workflow._pyfock_reads_exact_exchange.cache_clear)
        with patch("pyfock.XC.get_exact_exchange", side_effect=NotImplementedError("attenuates the exact exchange")):
            self.assertIn("pylibxc=7.0.0", workflow.functional_needs("HSE06"))
            self.assertIsNone(workflow.functional_needs("CAM-B3LYP"))
        workflow._pyfock_reads_exact_exchange.cache_clear()
        with patch("pyfock.XC.get_exact_exchange", side_effect=AttributeError("PyFock before 0.2.8")):
            self.assertIsNotNone(workflow.functional_needs("HSE06"))

    def test_runs_saved_before_the_density_fitting_choice_still_match(self):
        old = settings(conv_crit=1e-6, max_iterations=20)
        del old["density_fitting"]
        self.assertEqual(projects.fingerprint(old), "f99a46c147724301b3d0")  # as computed before the choice existed
        self.assertEqual(projects.fingerprint(dict(old, density_fitting=True)), "f99a46c147724301b3d0")
        without = projects.fingerprint(dict(old, density_fitting=False))
        self.assertNotEqual(without, "f99a46c147724301b3d0")
        self.assertEqual(without, projects.fingerprint(dict(old, density_fitting=False, auxbasis="def2-universal-jkfit")))


class CalculationTest(unittest.TestCase):
    def test_energies_agree_with_pyscf_with_and_without_density_fitting(self):
        for xc in ("CAM-B3LYP", "wB97X-V", "HF"):
            energies = {}
            for fitted in (True, False):
                with self.subTest(xc=xc, fitted=fitted):
                    result = quiet(workflow.run_scf, settings(xc, fitted))
                    self.assertTrue(result["dft"].converged)
                    self.assertEqual(bool(result["dft"].isDF), fitted)
                    self.assertAlmostEqual(quiet(workflow.compare_energy, result, PYSCF_XC_FUNCTIONALS)["energy"], result["energy"], delta=1e-6)
                    energies[fitted] = result["energy"]
            self.assertNotEqual(energies[True], energies[False])
            self.assertAlmostEqual(energies[True], energies[False], delta=1e-3)  # the fitting error in STO-3G

    def test_functional_without_a_pyscf_counterpart(self):
        self.assertFalse(workflow.has_pyscf_reference("rVV10"))
        with self.assertRaisesRegex(ValueError, "PySCF does not have rVV10"):
            workflow.compare_energy({"settings": settings("rVV10")}, PYSCF_XC_FUNCTIONALS)

    def test_scan_forces_add_up_to_zero(self):
        self.assertTrue(all("SCAN" in name for name in GRID_RESPONSE_FUNCTIONALS))
        forces = workflow.calculate_forces(quiet(workflow.run_scf, settings("SCAN", conv_crit=1e-8)))
        self.assertLess(abs(forces.sum(axis=0)).max(), 1e-6)
        self.assertTrue(calculator_options(settings("SCAN"), ".")["grid_response"])
        self.assertNotIn("grid_response", calculator_options(settings("PBE"), "."))

    def test_linearly_dependent_auxiliary_basis_is_explained(self):
        silver = dict(xyz_content=EXAMPLE_MOLECULES["AgCl"], use_sao_basis=False)
        with self.assertRaisesRegex(RuntimeError, "use spherical orbitals"):
            quiet(workflow.calculate_forces, quiet(workflow.run_scf, settings("HF", **silver)))
        with self.assertRaisesRegex(RuntimeError, "use spherical orbitals"):
            quiet(run_optimization, settings("HF", **silver, optimizer="LBFGS", fmax=0.05, max_cycles=1))
        with self.assertRaises(np.linalg.LinAlgError), workflow.explain_singular_fit(settings("HF", False)):
            raise np.linalg.LinAlgError("not from the fit")

    def test_optimization_without_density_fitting(self):
        for xc in ("HF", "wB97X-D"):
            done = quiet(run_optimization, settings(xc, False, auxbasis="", optimizer="LBFGS", fmax=0.05, max_cycles=15))
            self.assertTrue(done["converged"], xc)
            self.assertEqual(done["force_method"], "analytical")
        with self.assertRaisesRegex(ValueError, "switch density fitting off"):
            run_optimization(settings("HF", True, auxbasis=" ", optimizer="LBFGS", fmax=0.05, max_cycles=1))

    @unittest.skipIf(workflow.functional_needs("HSE06"), "pylibxc is not installed")
    def test_scripts_repeat_the_calculation(self):
        for xc, fitted in (("HSE06", False), ("SCAN", True)):
            with self.subTest(xc=xc):
                result = quiet(workflow.run_scf, settings(xc, fitted))
                result["actions"] = [{"kind": "forces"}, {"kind": "comparison", "xc": PYSCF_XC_FUNCTIONALS[xc]}]
                script = workflow.build_input_script(result)
                self.assertIn(f"dft.isDF = {fitted}", script)
                output = run_script(script)
                for label in ("Total energy (Ha):", "PySCF energy (Ha):"):
                    self.assertAlmostEqual(float(output.split(label)[1].split()[0]), result["energy"], delta=1e-6)

    def test_optimization_script_without_density_fitting(self):
        s = settings("HSE06", False)
        script = build_reproduction_script(
            xyz_content=s["xyz_content"], optimizer_name="LBFGS", force_convergence=0.05, functional="HSE06", basis_set="sto-3g",
            auxiliary_basis=s["auxbasis"], scf_convergence=1e-6, scf_max_iterations=20, use_sao_basis=True, grid_level=3,
            initial_guess="sano", density_fitting=False)
        compile(script, "<download>", "exec")
        self.assertIn("functional=[428],", script)
        self.assertIn("DF=False", script)
        self.assertNotIn("auxbasis=", script)


class EmbeddingTest(unittest.TestCase):
    def embedding(self, method, **changes):
        xyz = EMBEDDING_EXAMPLES["Water dimer"]
        fragments = detect_fragments(parse(xyz))
        return {**dict(xyz_content=xyz, method=method, active_atoms=fragments[0], subsystems=fragments, xc="PBE", xc_env=None, kedf="LC94",
                       basis_set="sto-3g", auxbasis="def2-universal-jfit", density_fitting=True, grid_level=2, conv_crit=1e-6,
                       max_iterations=50, fat_cycles=0, basis_expansion="monomolecular", harris_step=False, use_sao_basis=True, ncores=2),
                **changes}

    def test_with_and_without_density_fitting(self):
        for method in ("FDE", "sDFT"):
            fitted = quiet(run_embedding, self.embedding(method, xc="TPSSh", auxbasis="def2-universal-jkfit"))
            exact = quiet(run_embedding, self.embedding(method, xc="TPSSh", density_fitting=False, auxbasis=""))
            self.assertTrue(fitted["converged"] and exact["converged"])
            self.assertNotEqual(fitted["energy"], exact["energy"])
            self.assertAlmostEqual(fitted["energy"], exact["energy"], delta=2e-3)

    def test_script_without_density_fitting_repeats_the_run(self):
        s = self.embedding("sDFT", density_fitting=False)
        output = run_script(build_embedding_script(s, with_reference=True))
        self.assertAlmostEqual(float(output.split("Total energy (Ha):")[1].split()[0]), quiet(run_embedding, s)["energy"], delta=1e-6)

    def test_missing_exchange_correlation_energy_is_an_error(self):
        from pyfock import sDFT

        def outdated_kernel(calc):
            calc.energies = {"total": -100.0, "xc_subsystems": 0.0}
            return -100.0, None
        with patch.object(sDFT, "scf", outdated_kernel), self.assertRaisesRegex(RuntimeError, "no exchange–correlation energy for PBE"):
            quiet(run_embedding, self.embedding("sDFT"))
