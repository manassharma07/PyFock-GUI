"""Geometry optimization with PyFock forces and ASE optimizers, for the Home page."""

from io import StringIO
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np

import deployment
from calculation_workflow import density_fitting, explain_singular_fit, singular_fit_hint
from dft_options import GRID_RESPONSE_FUNCTIONALS, XC_FUNCTIONALS
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write as ase_write
from ase.optimize import (
    BFGS,
    BFGSLineSearch,
    FIRE,
    FIRE2,
    GPMin,
    LBFGS,
    LBFGSLineSearch,
    MDMin,
    ODE12r,
)


MAX_OPTIMIZATION_CYCLES = 10  # the hosted app's limit (deployment.HOSTED_LIMITS)
# PyFockCalculator falls back to finite-difference forces (6N extra SCFs per step) when the analytical
# gradient is unavailable, and only warns. The GUI optimizes with analytical forces only, so the warning
# is raised as an error instead, before any finite-difference SCF runs.
NUMERICAL_FALLBACK = "Analytical gradients are not available"
EV_PER_HARTREE = 27.211386245988

OPTIMIZERS = {
    "BFGS": BFGS,
    "BFGSLineSearch": BFGSLineSearch,
    "LBFGS": LBFGS,
    "LBFGSLineSearch": LBFGSLineSearch,
    "FIRE": FIRE,
    "FIRE2": FIRE2,
    "GPMin": GPMin,
    "MDMin": MDMin,
    "ODE12r": ODE12r,
}

OPTIMIZER_HELP = {
    "BFGS": "Full-memory quasi-Newton optimizer; a dependable choice for small molecules.",
    "BFGSLineSearch": "BFGS with a line search; may require extra energy and force evaluations.",
    "LBFGS": "Limited-memory BFGS; the recommended general-purpose default.",
    "LBFGSLineSearch": "Limited-memory BFGS with a line search.",
    "FIRE": "Damped-dynamics optimizer that is often robust for rough starting geometries.",
    "FIRE2": "ASE's newer FIRE variant with improved integration behavior.",
    "GPMin": "Gaussian-process optimizer intended mainly for small systems.",
    "MDMin": "Simple damped molecular-dynamics minimizer.",
    "ODE12r": "Adaptive ODE-based optimizer with automatic step-size control.",
}


def maximum_force(forces):
    """Return ASE's usual maximum per-atom force norm in eV/Angstrom."""
    force_array = np.asarray(forces, dtype=float)
    if force_array.size == 0:
        return 0.0
    return float(np.linalg.norm(force_array, axis=1).max())


def snapshot_with_results(atoms):
    """Copy an Atoms object and freeze its current energy and forces on the copy."""
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float).copy()
    frame = atoms.copy()
    frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
    return frame, energy, forces


def frames_to_extxyz(frames):
    """Serialize ASE frames to extXYZ, including calculator energy and forces."""
    if not frames:
        raise ValueError("At least one trajectory frame is required.")
    buffer = StringIO()
    ase_write(buffer, frames, format="extxyz", write_results=True)
    return buffer.getvalue()


def atoms_to_xyz(atoms):
    """Serialize an ASE Atoms object to ordinary XYZ."""
    buffer = StringIO()
    ase_write(buffer, atoms, format="xyz")
    return buffer.getvalue()


def calculator_options(settings, directory):
    """PyFockCalculator keyword arguments for the GUI's settings dict."""
    fitted = bool(settings.get("density_fitting", True))
    options = {
        "functional": XC_FUNCTIONALS.get(settings["xc_functional"], settings["xc_functional"]),
        "basis": settings["basis_set"],
        "auxbasis": (settings["auxbasis"].strip() or None) if fitted else None,
        "charge": 0,
        "ncores": int(settings["ncores"]),
        "DF": fitted,
        "save_ao_values": True,
        "sao": bool(settings["use_sao_basis"]),
        "conv_crit": float(settings["conv_crit"]),
        "max_itr": int(settings["max_iterations"]),
        "gridsLevel": int(settings["grid_level"]),
        "dmat_guess_method": settings["initial_guess"],
        "directory": str(directory),
        # One process for all steps: no Python start-up and imports per step.
        "run_in_process": True,
    }
    dispersion = settings.get("dispersion")
    if dispersion:
        options["dispersion"] = True
        options["dispersion_kwargs"] = {"xc": dispersion["method"], "damping": dispersion["version"],
                                        "atm": bool(dispersion["atm"])}
    if settings["xc_functional"] in GRID_RESPONSE_FUNCTIONALS:
        options["grid_response"] = True
    if settings.get("use_gpu"):
        options["use_gpu"] = True
    return options


def run_optimization(settings, on_step=None):
    """Relax settings["xyz_content"] with PyFock energies and forces and an ASE optimizer.

    settings: the SCF settings of the Home page plus optimizer, fmax (eV/Å), max_cycles and
    use_gpu (only honoured when the caller found a GPU). on_step(records) is called after every
    optimization cycle with the list of rows recorded so far.
    """
    from ase.io import read
    from pyfock import Basis, Mol, PyFockCalculator

    if settings["optimizer"] not in OPTIMIZERS:
        raise ValueError("Unsupported optimizer: %s" % settings["optimizer"])
    if settings.get("density_fitting", True) and not settings["auxbasis"].strip():
        raise ValueError("Please provide an auxiliary basis, or switch density fitting off.")
    start = read(StringIO(settings["xyz_content"].strip() + "\n"), format="xyz")
    if int(np.sum(start.numbers)) % 2:
        raise ValueError("This molecule has an odd number of electrons. PyFock in this GUI runs neutral, "
                         "closed-shell molecules only.")
    max_cycles = int(settings["max_cycles"])
    started_at = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pyfock_geometry_opt_") as run_dir:
        run_path = Path(run_dir)
        input_path = run_path / "molecule.xyz"
        input_path.write_text(settings["xyz_content"].strip() + "\n", encoding="utf-8")
        mol = Mol(coordfile=str(input_path), charge=0)
        basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name=settings["basis_set"])})
        basis_functions = int(basis.bfs_nao)
        deployment.check_size(basis_functions)

        atoms = start.copy()
        atoms.calc = PyFockCalculator(**calculator_options(settings, run_path / "calculation"))
        optimizer_log = StringIO()
        optimizer = OPTIMIZERS[settings["optimizer"]](atoms, logfile=optimizer_log)
        frames, records = [], []

        def record():
            frame, energy, forces = snapshot_with_results(atoms)
            frames.append(frame)
            records.append({
                "Cycle": int(optimizer.get_number_of_steps()),
                "Energy (eV)": energy,
                "Maximum Force (eV/Å)": maximum_force(forces),
                "SCF Iterations": atoms.calc.pyfock_results.get("niter"),
            })
            if on_step is not None:
                on_step(records)

        optimizer.attach(record, interval=1)
        warnings.filterwarnings("error", message=NUMERICAL_FALLBACK)  # re-adding the same filter is a no-op
        try:
            with explain_singular_fit(settings):
                converged = bool(optimizer.run(fmax=float(settings["fmax"]), steps=max_cycles))
        except UserWarning as exc:
            if NUMERICAL_FALLBACK not in str(exc):
                raise
            reason = str(exc).split(". Falling back")[0].rstrip(".")
            if "singular" in reason.lower() and density_fitting(settings):
                raise RuntimeError(f"{reason}. {singular_fit_hint(settings)}") from None
            raise ValueError(reason + ". Geometry optimization here uses analytical forces only.") from None
        if not frames:
            record()
        force_method = atoms.calc.pyfock_results.get("force_method_used", "unknown")
    final = frames[-1]
    return {
        "basis_functions": basis_functions,
        "converged": converged,
        "elapsed": time.perf_counter() - started_at,
        "force_method": force_method,
        "frames": [{"positions": frame.get_positions().copy(), "energy_ev": float(frame.get_potential_energy()),
                    "forces_ev": np.asarray(frame.get_forces(), dtype=float).copy()} for frame in frames],
        "symbols": final.get_chemical_symbols(),
        "records": records,
        "optimized_xyz": atoms_to_xyz(final),
        "optimized_extxyz": frames_to_extxyz([final]),
        "trajectory_extxyz": frames_to_extxyz(frames),
        "optimizer_log": optimizer_log.getvalue(),
    }


def build_reproduction_script(
    xyz_content,
    optimizer_name,
    force_convergence,
    functional,
    basis_set,
    auxiliary_basis,
    scf_convergence,
    scf_max_iterations,
    use_sao_basis,
    grid_level,
    initial_guess,
    ncores=1,
    max_cycles=MAX_OPTIMIZATION_CYCLES,
    dispersion=None,
    use_gpu=False,
    density_fitting=True,
):
    """Build a standalone PyFock + ASE script matching the page settings."""
    if optimizer_name not in OPTIMIZERS:
        raise ValueError("Unsupported optimizer: %s" % optimizer_name)

    xyz_text = xyz_content.strip().replace('\\', '\\\\').replace('"', '\\"')
    xc = XC_FUNCTIONALS.get(functional, functional)
    extra_options = ""
    if density_fitting:
        auxbasis_note, auxbasis_line = "auxiliary density-fitting basis", f"    auxbasis={auxiliary_basis!r},\n"
    else:
        auxbasis_note, auxbasis_line = "exact four-center integrals (DF=False)", ""
    functional_comment = "" if isinstance(xc, str) else f"  # {functional}, evaluated with pylibxc"
    if dispersion:
        extra_options += (
            "    # DFT-D3 dispersion correction (needs: pip install dftd3)\n"
            f"    dispersion=True,\n    dispersion_kwargs={{'xc': {dispersion['method']!r}, "
            f"'damping': {dispersion['version']!r}, 'atm': {bool(dispersion['atm'])!r}}},\n"
        )
    if functional in GRID_RESPONSE_FUNCTIONALS:
        extra_options += "    # SCAN needs forces that include the response of the integration grid\n    grid_response=True,\n"
    if use_gpu:
        extra_options += (
            "    # Run every SCF and gradient on an NVIDIA GPU (needs CuPy, e.g. pip install cupy-cuda12x)\n"
            "    use_gpu=True,\n"
        )
    return f'''# PyFock geometry optimization generated by PyFock GUI
import os

# Set the CPU core count before importing numerical libraries.
ncores = {int(ncores)}
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = str(ncores)

from ase.io import read, write
from ase.optimize import {optimizer_name}
from pyfock import PyFockCalculator

# XYZ coordinates
xyz_content = """
{xyz_text}
""".strip() + "\\n"
with open("molecule.xyz", "w", encoding="utf-8") as handle:
    handle.write(xyz_content)

# Create the ASE molecule from the XYZ coordinates.
atoms = read("molecule.xyz")

# Attach PyFock with the orbital basis, {auxbasis_note},
# functional, native grid level, and initial guess used for each SCF calculation.
atoms.calc = PyFockCalculator(
    functional={xc!r},{functional_comment}
    basis={basis_set!r},
{auxbasis_line}    charge=0,
    ncores=ncores,
    DF={bool(density_fitting)!r},
    save_ao_values=True,
    sao={bool(use_sao_basis)!r},
    conv_crit={float(scf_convergence)!r},
    max_itr={int(scf_max_iterations)},
    gridsLevel={int(grid_level)},
    dmat_guess_method={initial_guess!r},
{extra_options}    # Keep all steps in this process: no Python start-up and imports per step.
    run_in_process=True,
    directory="pyfock_geometry_optimization",
)

optimizer = {optimizer_name}(
    atoms,
    trajectory="optimization.traj",
    logfile="optimization.log",
)
converged = optimizer.run(
    fmax={float(force_convergence)!r},
    steps={int(max_cycles)},  # Increase this freely when running locally.
)

trajectory = read("optimization.traj", index=":")
write("optimization_trajectory.extxyz", trajectory, format="extxyz")
write("optimized_geometry.extxyz", atoms, format="extxyz")

print("Converged:", converged)
print("Optimization cycles:", optimizer.get_number_of_steps())
print("Final energy (eV):", atoms.get_potential_energy())
print("Final maximum force (eV/Angstrom):", max(
    (force**2).sum()**0.5 for force in atoms.get_forces()
))
'''
