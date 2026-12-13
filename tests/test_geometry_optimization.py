"""The optimizer behind the Home page uses analytical forces only (runs real PyFock on water in STO-3G)."""
import contextlib
import importlib
import io
import unittest
from unittest.mock import patch

from geometry_optimization import run_optimization

WATER = "3\ndistorted water\nO 0 0 0.117790\nH 0 0.82 -0.43\nH 0 -0.70 -0.52\n"


def settings(xc):
    return dict(xyz_content=WATER, basis_set="sto-3g", auxbasis="def2-universal-jfit", xc_functional=xc, grid_level=3,
                initial_guess="sano", conv_crit=1e-7, max_iterations=40, ncores=2, use_sao_basis=True, dispersion=None,
                optimizer="LBFGS", fmax=0.02, max_cycles=2, use_gpu=False)


class GeometryOptimizationTest(unittest.TestCase):
    def test_hybrid_uses_analytical_forces(self):
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = run_optimization(settings("B3LYP"))
        self.assertEqual(outcome["force_method"], "analytical")

    def test_never_falls_back_to_numerical_forces(self):
        # If PyFock's analytical gradient is unavailable, the calculator would switch to finite differences
        # (6N extra SCFs per step); the GUI stops with an error instead.
        # pyfock.DFT_Grad is the class, which hides the module of the same name: patch through the modules
        grad, numgrad = importlib.import_module("pyfock.DFT_Grad"), importlib.import_module("pyfock.DFT_NumGrad")
        with patch.object(grad, "DFT_Grad", side_effect=ValueError("not implemented for this functional")), \
             patch.object(numgrad, "DFT_NumGrad") as numerical, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "not implemented for this functional.*analytical forces only"):
                run_optimization(settings("PBE"))
        numerical.assert_not_called()


if __name__ == "__main__":
    unittest.main()
