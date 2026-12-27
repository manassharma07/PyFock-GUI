"""Frozen-density embedding (FDE) and subsystem DFT (sDFT) runs for the embedding page."""
import os
from io import StringIO
from pathlib import Path
import tempfile
import time

import numpy as np

import deployment
from ase.data import covalent_radii
from ase.io import read

FDE_ENERGY_TERMS = [
    ("kinetic", "Kinetic (subsystems)"), ("nuclear_attraction", "Nuclear attraction"), ("ecp", "ECP"),
    ("coulomb", "Coulomb (J)"), ("xc_active", "XC, active subsystem"), ("xc_env", "XC, environment"),
    ("exact_exchange_active", "Exact exchange, active"), ("exact_exchange_env", "Exact exchange, environment"),
    ("xc_nonadditive", "Non-additive XC"), ("kinetic_nonadditive", "Non-additive kinetic"),
    ("nuclear_repulsion", "Nuclear repulsion"),
]
SDFT_ENERGY_TERMS = [
    ("kinetic", "Kinetic (subsystems)"), ("nuclear_attraction_and_ecp", "Nuclear attraction (+ ECP)"),
    ("coulomb", "Coulomb (J)"), ("xc", "XC"), ("exact_exchange", "Exact exchange"),
    ("xc_nonadditive", "Non-additive XC"), ("kinetic_nonadditive", "Non-additive kinetic"),
    ("nuclear_repulsion", "Nuclear repulsion"),
]


def parse(xyz_text):
    return read(StringIO(xyz_text.strip() + "\n"), format="xyz")


def detect_fragments(atoms, bond_scale=1.25):
    """Covalently bound fragments (connected atoms), as PyFock's sDFT finds them by default."""
    count = len(atoms)
    radii = covalent_radii[atoms.get_atomic_numbers()]
    distances = atoms.get_all_distances()
    bonded = distances < bond_scale * (radii[:, None] + radii[None, :])
    seen, fragments = [False] * count, []
    for first in range(count):
        if seen[first]:
            continue
        seen[first], stack, members = True, [first], []
        while stack:
            atom = stack.pop()
            members.append(atom)
            for other in np.nonzero(bonded[atom])[0]:
                if not seen[other]:
                    seen[other] = True
                    stack.append(int(other))
        fragments.append(sorted(members))
    return sorted(fragments, key=lambda members: members[0])


def run_embedding(settings):
    """Run FDE or sDFT.

    settings: xyz_content, method ("FDE" or "sDFT"), active_atoms (FDE), subsystems (sDFT, lists
    of atom indices), xc, xc_env (FDE, None for the same functional), kedf, basis_set, auxbasis,
    grid_level, conv_crit, max_iterations, fat_cycles (FDE), basis_expansion, harris_step,
    use_sao_basis, density_fitting, ncores and use_gpu (only honoured when the caller found a GPU).
    """
    from pyfock import FDE, Basis, Mol, sDFT

    atoms = parse(settings["xyz_content"])
    if int(np.sum(atoms.numbers)) % 2:
        raise ValueError("This system has an odd number of electrons; FDE and sDFT here need closed-shell subsystems.")
    with tempfile.TemporaryDirectory(prefix="pyfock_embedding_") as directory:
        path = Path(directory) / "system.xyz"
        path.write_text(settings["xyz_content"].strip() + "\n", encoding="utf-8")
        mol = Mol(coordfile=str(path))
        basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name=settings["basis_set"])})
        deployment.check_size(int(basis.bfs_nao))
        fitted = bool(settings.get("density_fitting", True))
        auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name=settings["auxbasis"])}) if fitted else None
        common = dict(auxbasis=auxbasis, xc=settings["xc"], kedf=settings["kedf"], conv_crit=float(settings["conv_crit"]),
                      gridsLevel=int(settings["grid_level"]), ncores=int(settings["ncores"]),
                      basis_expansion=settings["basis_expansion"], use_gpu=bool(settings.get("use_gpu")))
        started = time.perf_counter()
        if settings["method"] == "FDE":
            calc = FDE(mol, basis, active_atoms=settings["active_atoms"], xc_env=settings.get("xc_env"), **common)
            calc.fat_cycles = int(settings["fat_cycles"])
            calc.max_itr = int(settings["max_iterations"])
            calc.embedding_potential_file = str(Path(directory) / "embdpot")
        else:
            calc = sDFT(mol, basis, subsystems=settings["subsystems"], **common)
            calc.max_cycles = int(settings["max_iterations"])
        calc.isDF = fitted  # False: exact four-center integrals
        calc.sao = bool(settings["use_sao_basis"])
        calc.harris_step = bool(settings["harris_step"])
        energy, _ = calc.scf()
        elapsed = time.perf_counter() - started
        # Numba does not notice when a file its compiled kernels depend on changes (as in a development checkout of
        # PyFock), and an outdated kernel leaves out a newer functional without an error.
        if any(calc.energies.get(key) == 0.0 for key in ("xc_active", "xc_env", "xc_subsystems")):
            raise RuntimeError(f"PyFock returned no exchange–correlation energy for {settings['xc']}, so this result would be wrong. "
                               "Its compiled Numba kernels are outdated: delete the eval_xc_emb_helpers.*.nbi and .nbc files in "
                               "pyfock/Integrals/__pycache__ and run again.")
        outcome = {
            "settings": dict(settings), "energy": float(energy), "elapsed": elapsed, "basis_functions": int(basis.bfs_nao),
            "converged": bool(calc.converged),
            "energies": {k: (float(v) if np.ndim(v) == 0 else np.asarray(v, dtype=float).tolist())
                         for k, v in calc.energies.items() if isinstance(v, (int, float, np.number, np.ndarray, list))},
            "harris_energy": None if calc.Harris_energy is None else float(calc.Harris_energy),
            "timings": {k: float(v) for k, v in (calc.timings or {}).items() if isinstance(v, (int, float, np.number))},
        }
        if settings["method"] == "FDE":
            outcome["fat_energies"] = [float(e) for e in calc.fat_energies]
            outcome["fat_converged"] = calc.fat_converged
            outcome["embedding_potential"] = np.asarray(calc.embedding_potential, dtype=float)
            npz = Path(directory) / "embdpot.npz"
            outcome["embedding_potential_npz"] = npz.read_bytes() if npz.exists() else None
            outcome["active_orbital_energies"] = np.asarray(calc.mo_energies_active, dtype=float).ravel().tolist()
            outcome["electrons_active"] = float(calc.energies.get("electrons_active", 0.0))
        else:
            outcome["iterations"] = int(calc.niter)
            outcome["scf_energies"] = [float(e) for e in calc.scf_energies]
            outcome["nsub"] = int(calc.nsub)
    return outcome


def run_kohn_sham_reference(settings):
    """Kohn-Sham DFT of the whole system with the same functional, basis sets and grid."""
    from calculation_workflow import run_scf
    reference = run_scf(dict(
        xyz_content=settings["xyz_content"], basis_set=settings["basis_set"], auxbasis=settings["auxbasis"],
        xc_functional=settings["xc"], grid_level=int(settings["grid_level"]), initial_guess="sano",
        conv_crit=float(settings["conv_crit"]), max_iterations=50, ncores=int(settings["ncores"]),
        use_sao_basis=bool(settings["use_sao_basis"]), use_gpu=bool(settings.get("use_gpu")),
        density_fitting=bool(settings.get("density_fitting", True)),
    ))
    return {"energy": float(reference["energy"]), "elapsed": float(reference["elapsed"]),
            "converged": bool(reference["dft"].converged), "iterations": int(reference["dft"].niter)}


def build_embedding_script(settings, use_gpu=False, with_reference=False):
    """A standalone PyFock script for the same FDE or sDFT calculation."""
    xyz_text = settings["xyz_content"].strip().replace("\\", "\\\\").replace('"', '\\"')
    gpu = ", use_gpu=True" if use_gpu else ""
    fitted = bool(settings.get("density_fitting", True))
    auxbasis_line = (f'auxbasis = Basis(mol, {{"all": Basis.load(mol=mol, basis_name={settings["auxbasis"]!r})}})' if fitted
                     else "auxbasis = None  # no density fitting: exact four-center integrals (isDF = False)")
    head = f'''# PyFock {'frozen-density embedding' if settings['method'] == 'FDE' else 'subsystem DFT'} generated by PyFock GUI
import os

ncores = {int(settings['ncores'])}
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = str(ncores)

from pyfock import Basis, Mol, {'FDE' if settings['method'] == 'FDE' else 'sDFT'}
'''
    if use_gpu:
        head += "# use_gpu=True needs an NVIDIA GPU and CuPy (e.g. pip install cupy-cuda12x).\n"
    head += f'''
xyz_content = """
{xyz_text}
""".strip() + "\\n"
with open("system.xyz", "w") as handle:
    handle.write(xyz_content)

mol = Mol(coordfile="system.xyz")
basis = Basis(mol, {{"all": Basis.load(mol=mol, basis_name={settings['basis_set']!r})}})
{auxbasis_line}
'''
    if settings["method"] == "FDE":
        body = f'''
# Atoms {', '.join(str(i + 1) for i in settings['active_atoms'])} (counting from 1) form the active subsystem; all others the environment.
fde = FDE(mol, basis, active_atoms={list(settings['active_atoms'])!r}, auxbasis=auxbasis,
          xc={settings['xc']!r}, xc_env={settings.get('xc_env')!r}, kedf={settings['kedf']!r},
          conv_crit={float(settings['conv_crit'])!r}, gridsLevel={int(settings['grid_level'])}, ncores=ncores,
          basis_expansion={settings['basis_expansion']!r}{gpu})
fde.fat_cycles = {int(settings['fat_cycles'])}   # freeze-and-thaw cycles (0: the environment keeps its isolated density)
fde.max_itr = {int(settings['max_iterations'])}
fde.sao = {bool(settings['use_sao_basis'])!r}
fde.isDF = {fitted!r}
fde.harris_step = {bool(settings['harris_step'])!r}
energy, dmat_active = fde.scf()

print("Total energy (Ha):", energy)
print("Energy after the initial step and every freeze-and-thaw cycle:", fde.fat_energies)
print("Non-additive kinetic energy (Ha):", fde.energies["kinetic_nonadditive"])
print("Non-additive XC energy (Ha):", fde.energies["xc_nonadditive"])
if fde.harris_step:
    print("Harris energy (Ha):", fde.Harris_energy)
# The embedding potential of the active subsystem was written to embdpot.npz and embdpot.
'''
    else:
        body = f'''
# Every subsystem is a list of atom indices (counting from 0); all are relaxed together.
sdft = sDFT(mol, basis, subsystems={settings['subsystems']!r}, auxbasis=auxbasis,
            xc={settings['xc']!r}, kedf={settings['kedf']!r}, conv_crit={float(settings['conv_crit'])!r},
            gridsLevel={int(settings['grid_level'])}, ncores=ncores, basis_expansion={settings['basis_expansion']!r}{gpu})
sdft.max_cycles = {int(settings['max_iterations'])}
sdft.sao = {bool(settings['use_sao_basis'])!r}
sdft.isDF = {fitted!r}
sdft.harris_step = {bool(settings['harris_step'])!r}
energy, dmats = sdft.scf()

print("Number of subsystems:", sdft.nsub)
print("Total energy (Ha):", energy)
print("Non-additive kinetic energy (Ha):", sdft.energies["kinetic_nonadditive"])
print("Cycles:", sdft.niter)
if sdft.harris_step:
    print("Harris energy (Ha):", sdft.Harris_energy)
'''
    if with_reference:
        body += f'''
# Kohn-Sham DFT of the whole system for comparison
from pyfock import DFT
dft = DFT(mol, basis, auxbasis, xc={settings['xc']!r}, gridsLevel={int(settings['grid_level'])}, ncores=ncores{gpu})
dft.sao = {bool(settings['use_sao_basis'])!r}
dft.isDF = {fitted!r}
dft.conv_crit = {float(settings['conv_crit'])!r}
reference, _ = dft.scf()
print("Kohn-Sham DFT energy (Ha):", reference)
print("Embedding error (mHa):", (energy - reference) * 1000)
'''
    return head + body
