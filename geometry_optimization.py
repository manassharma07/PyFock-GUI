"""Geometry optimization with PyFock forces and ASE optimizers, for the Home page."""

from io import StringIO
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np

import calculation_workflow
import deployment
import open_shell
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
        **open_shell.mol_options(settings),
        **open_shell.dft_options(settings),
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


def starting_multiplicity(settings):
    """The multiplicity that the SCF finds for the starting structure when none was given.

    It then holds for the whole path: a moment found anew at every step could change between two
    steps, and the energy would jump.
    """
    result = calculation_workflow.run_scf(settings)
    if not result["dft"].converged:
        raise ValueError("The SCF of the starting structure did not converge, so its multiplicity is not known. "
                         f"{open_shell.convergence_hint()} You can also choose the multiplicity yourself.")
    return open_shell.found_multiplicity(result["dft"])


def run_optimization(settings, on_step=None):
    """Relax settings["xyz_content"] with PyFock energies and forces and an ASE optimizer.

    settings: the SCF settings of the Home page plus optimizer, fmax (eV/Å), max_cycles and
    use_gpu (only honoured when the caller found a GPU). on_step(records) is called after every
    optimization cycle with the list of rows recorded so far. "multiplicity" of the outcome is the
    one of every step: the chosen one, or the one the SCF found for the starting structure.
    """
    from ase.io import read
    from pyfock import Basis, Mol, PyFockCalculator

    if settings["optimizer"] not in OPTIMIZERS:
        raise ValueError("Unsupported optimizer: %s" % settings["optimizer"])
    if settings.get("density_fitting", True) and not settings["auxbasis"].strip():
        raise ValueError("Please provide an auxiliary basis, or switch density fitting off.")
    start = read(StringIO(settings["xyz_content"].strip() + "\n"), format="xyz")
    open_shell.check(settings)
    max_cycles = int(settings["max_cycles"])
    started_at = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pyfock_geometry_opt_") as run_dir:
        run_path = Path(run_dir)
        input_path = run_path / "molecule.xyz"
        input_path.write_text(settings["xyz_content"].strip() + "\n", encoding="utf-8")
        mol = Mol(coordfile=str(input_path), **open_shell.mol_options(settings))
        basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name=settings["basis_set"])})
        basis_functions = int(basis.bfs_nao)
        deployment.check_size(basis_functions)
        if open_shell.spin_settings(settings)["multiplicity"] is None:
            settings = open_shell.with_multiplicity(settings, starting_multiplicity(settings))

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
        except RuntimeError as exc:
            if "did not converge" not in str(exc):
                raise
            raise RuntimeError(f"The SCF of cycle {len(frames)} did not converge. {open_shell.convergence_hint()}") from exc
        if not frames:
            record()
        force_method = atoms.calc.pyfock_results.get("force_method_used", "unknown")
    final = frames[-1]
    return {
        "basis_functions": basis_functions,
        "converged": converged,
        "elapsed": time.perf_counter() - started_at,
        "force_method": force_method,
        "multiplicity": open_shell.spin_settings(settings)["multiplicity"],
        "frames": [{"positions": frame.get_positions().copy(), "energy_ev": float(frame.get_potential_energy()),
                    "forces_ev": np.asarray(frame.get_forces(), dtype=float).copy()} for frame in frames],
        "symbols": final.get_chemical_symbols(),
        "records": records,
        "optimized_xyz": atoms_to_xyz(final),
        "optimized_extxyz": frames_to_extxyz([final]),
        "trajectory_extxyz": frames_to_extxyz(frames),
        "optimizer_log": optimizer_log.getvalue(),
    }


def to_hartree(energy_ev):
    """An energy of PyFockCalculator in Hartree, with the calculator's own factor.

    That factor differs from the CODATA value of the pages by 2e-6, which is 2e-4 Ha for the energy of water."""
    from pyfock import Data
    return energy_ev / Data.au2eVFactor


def final_forces(opt, energy_ha, multiplicity, conv_crit):
    """The forces (Ha/Bohr) at the optimized structure, which the last step of the optimization calculated.

    The other arguments describe the converged SCF done there with the same settings. If it found another electronic
    state than the optimization (another multiplicity or energy), the forces are not its own: None."""
    from pyfock import Data
    last = opt["frames"][-1]
    if opt.get("multiplicity") not in (None, multiplicity):
        return None
    if abs(to_hartree(last["energy_ev"]) - energy_ha) > max(1e-5, 10 * float(conv_crit)):
        return None
    return np.asarray(last["forces_ev"], dtype=float) * Data.Bohr2AngsFactor / Data.au2eVFactor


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
    spin=None,
):
    """Build a standalone PyFock + ASE script matching the page settings.

    spin: a dict with the charge and spin state (open_shell.DEFAULTS), such as the page's settings."""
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
    spin_state = open_shell.spin_settings(spin or {})
    polarized = spin_state["spin_polarized"]
    options = {**open_shell.mol_options(dict(spin_state, xyz_content=xyz_content)), **open_shell.dft_options(spin_state)}
    charge = options.pop("charge", 0)
    if polarized and spin_state["multiplicity"] is None:
        extra_options += (
            "    # Without a multiplicity, the SCF of every step finds the number of unpaired electrons. Add the one it\n"
            "    # finds first (multiplicity=...), so that it does not change along the path.\n"
        )
    elif polarized:
        extra_options += "    # Spin state: multiplicity 2S+1; the alpha and beta electrons have orbitals of their own\n"
    extra_options += "".join(f"    {name}={value!r},\n" for name, value in options.items())
    if use_gpu:
        extra_options += (
            "    # Run every SCF and gradient on an NVIDIA GPU (needs CuPy, e.g. pip install cupy-cuda12x)\n"
            "    use_gpu=True,\n"
        )
        if polarized:
            extra_options += "    # (spin-polarized calculations run on the CPU in any case for now)\n"
    spin_lines = '''print("Unpaired electrons:", atoms.get_magnetic_moment())
print("Mulliken spin populations:", atoms.get_magnetic_moments())
''' if polarized else ""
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

# Create the ASE molecule from the XYZ coordinates (plain XYZ: the title line is only a title).
atoms = read("molecule.xyz", format="xyz")

# Attach PyFock with the orbital basis, {auxbasis_note},
# functional, native grid level, and initial guess used for each SCF calculation.
atoms.calc = PyFockCalculator(
    functional={xc!r},{functional_comment}
    basis={basis_set!r},
{auxbasis_line}    charge={charge},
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
{spin_lines}'''
