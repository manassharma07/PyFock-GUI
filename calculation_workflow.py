"""Session-owned SCF results and optional post-SCF calculations."""
import contextlib
import functools
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

import analysis
import deployment
import open_shell
from dft_options import GRID_RESPONSE_FUNCTIONALS, PYSCF_XC_FUNCTIONALS, XC_FUNCTIONALS


@functools.lru_cache(maxsize=1)
def gpu_status():
    """(True, GPU name) when PyFock can run on a CUDA GPU here, else (False, the reason)."""
    if importlib.util.find_spec("cupy") is None:
        return False, "CuPy is not installed"
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            return False, "no CUDA GPU was found"
        name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
        return True, name.decode() if isinstance(name, bytes) else str(name)
    except Exception as exc:  # a driver or runtime problem: run on the CPU
        return False, f"the CUDA GPU is not usable ({exc})"


def dftd3_available():
    """Whether the simple-dftd3 package that PyFock's D3 correction uses is installed."""
    return importlib.util.find_spec("dftd3") is not None


@functools.lru_cache(maxsize=None)
def _pyfock_reads_exact_exchange(ids):
    """Whether PyFock gets the exact exchange of these LibXC functionals from the installed pylibxc."""
    from pyfock import XC
    try:
        XC.get_exact_exchange(list(ids), use_libxc=True)
    except NotImplementedError:
        return False
    return True


def functional_needs(functional):
    """What has to be installed before this functional can run on this machine, or None when it can."""
    if functional == "Skala-1.1":
        if importlib.util.find_spec("torch") is None:
            return "PyTorch (pip install torch)"
        if not os.environ.get("SKALA_LOCAL_MODEL_PATH") and importlib.util.find_spec("huggingface_hub") is None:
            return "huggingface_hub (pip install huggingface_hub)"
    elif isinstance(XC_FUNCTIONALS.get(functional), list):
        if importlib.util.find_spec("pylibxc") is None or not _pyfock_reads_exact_exchange(tuple(XC_FUNCTIONALS[functional])):
            return "pylibxc 7.0 (conda install -c conda-forge pylibxc=7.0.0)"
    return None


def density_fitting(settings):
    """Whether the settings use density fitting (RI). Settings saved before there was a choice do."""
    return bool(settings.get("density_fitting", True))


def singular_fit_hint(settings):
    """What to change when the auxiliary basis is linearly dependent (heavy atoms with Cartesian functions)."""
    ways = "switch density fitting off under Advanced" if settings["use_sao_basis"] else \
        "use spherical orbitals (SAO), or switch density fitting off under Advanced"
    return f"The auxiliary basis {settings['auxbasis']} is probably linearly dependent for this molecule: {ways}."


@contextlib.contextmanager
def explain_singular_fit(settings):
    """Add that hint to a singular-matrix error."""
    try:
        yield
    except np.linalg.LinAlgError as exc:
        if not density_fitting(settings):
            raise
        raise RuntimeError(f"{str(exc).rstrip('.')}. {singular_fit_hint(settings)}") from exc


def has_pyscf_reference(functional):
    """Whether PySCF has this functional, for the PySCF check."""
    return functional == "HF" or functional in PYSCF_XC_FUNCTIONALS


def use_gpu_for(settings):
    """The GPU is used when it was asked for and this machine has one; otherwise the CPU, which also runs every
    spin-polarized calculation (PyFock has no GPU version of them yet)."""
    return bool(settings.get("use_gpu")) and not settings.get("spin_polarized") and gpu_status()[0]


def cpu_reason(settings):
    """Why a calculation for which the GPU was asked runs on the CPU here, or None when it uses the GPU."""
    if settings.get("spin_polarized"):
        return "PyFock runs spin-polarized calculations on the CPU for now"
    here, reason = gpu_status()
    return None if here else f"{reason} on this machine"


def build_system(settings):
    """PyFock's molecule and orbital basis for the settings' structure and basis set."""
    from pyfock import Basis, Mol
    with tempfile.TemporaryDirectory() as directory:
        xyz_path = Path(directory) / 'molecule.xyz'
        xyz_path.write_text(settings['xyz_content'])
        mol = Mol(coordfile=str(xyz_path), **open_shell.mol_options(settings))
        basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=settings['basis_set'])})
    return mol, basis


def run_scf(settings, start_dmat=None):
    """Run the SCF. start_dmat: a converged density matrix of the same calculation to start from, or those of
    both spins (for forces on a saved result: the SCF then takes one or two iterations)."""
    from pyfock import Basis, DFT

    open_shell.check(settings)
    mol, basis = build_system(settings)
    deployment.check_size(int(basis.bfs_nao))
    fitted = density_fitting(settings)
    auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=settings['auxbasis'])}) if fitted else None
    dispersion = settings.get('dispersion')
    on_gpu = use_gpu_for(settings)
    dft = DFT(mol, basis, auxbasis, xc=XC_FUNCTIONALS.get(settings['xc_functional'], settings['xc_functional']),
              gridsLevel=settings['grid_level'], dmat_guess_method=settings['initial_guess'],
              use_gpu=on_gpu, dispersion=dispersion['method'] if dispersion else None)
    if dispersion:
        dft.dispersion_version = dispersion['version']
        dft.dispersion_atm = bool(dispersion['atm'])
    dft.isDF = fitted  # False: exact four-center integrals
    dft.conv_crit = settings['conv_crit']
    dft.max_itr = settings['max_iterations']
    dft.ncores = settings['ncores']
    dft.save_ao_values = True
    dft.sao = settings['use_sao_basis']
    for name, value in open_shell.dft_options(settings).items():
        setattr(dft, name, value)
    if start_dmat is not None:
        start_dmat = np.asarray(start_dmat, dtype=float)
        dft.dmat = tuple(start_dmat) if start_dmat.ndim == 3 else start_dmat
        # Prune the grid with the usual initial guess, so the grid is that of the original SCF.
        dft.grid_pruning_use_core_guess = True
    started = time.perf_counter()
    with explain_singular_fit(settings):
        energy, *dmats = dft.scf()  # one density matrix, or those of the alpha and beta electrons
    return dict(settings=dict(settings), dft=dft, mol=mol, basis=basis,
                energy=energy, dmat=sum(dmats), dmat_spins=tuple(dmats) if len(dmats) == 2 else None, elapsed=time.perf_counter()-started,
                actions=[], cubes={}, forces=None, dipole=None, comparison=None, charges={}, localized={}, log='',
                dispersion_energy=float(getattr(dft, 'Edisp', 0.0) or 0.0),
                ran_on_gpu=bool(on_gpu and getattr(dft, 'use_gpu', False)))


def calculate_forces(result):
    from pyfock import DFT_Grad
    # None: PyFock's default (no grid response, except for Skala)
    response = True if result['settings']['xc_functional'] in GRID_RESPONSE_FUNCTIONALS else None
    with explain_singular_fit(result['settings']):
        return np.asarray(DFT_Grad(result['dft'], grid_response=response).calculate()['forces'])


def calculate_dipole(result):
    from pyfock import Integrals
    integrals = Integrals.dipole_moment_mat_symm(result['basis'])
    return np.asarray(result['mol'].get_dipole_moment(integrals, result['dmat']))


def generate_cube(result, orbital, resolution):
    """A cube file as text: the electron density (orbital None), the spin density (open_shell.SPIN_DENSITY), a localized
    orbital (named as in analysis.py) or an orbital of the SCF."""
    from pyfock import Utils
    mol, basis, dft = result['mol'], result['basis'], result['dft']
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / 'values.cube')
        options = dict(nx=resolution, ny=resolution, nz=resolution, ncores=result['settings']['ncores'])
        if orbital is None:
            Utils.write_density_cube(mol, basis, result['dmat'], path, **options)
        elif orbital == open_shell.SPIN_DENSITY:
            if result.get('dmat_spins') is None:
                raise ValueError('a closed shell has no spin density')
            alpha, beta = result['dmat_spins']
            Utils.write_density_cube(mol, basis, alpha - beta, path, quantity='spin density', **options)
        else:
            if analysis.is_localized(orbital):
                coefficients = analysis.orbital_coefficients(result.get('localized'), orbital)
            else:
                spin, index = open_shell.split(orbital)
                coefficients = getattr(dft, 'mo_coefficients' if spin is None else f'mo_coefficients_{spin}')[:, index]
            if dft.sao:
                coefficients = basis.cart2sph_basis().T @ coefficients
            Utils.write_orbital_cube(mol, basis, coefficients, path, **options)
        return Path(path).read_text()


def _pyscf_spin_start(mf, mol, spin_populations):
    """Starting densities (alpha, beta) for PySCF: its atomic densities, divided between the spins as PyFock's result is,
    so that both programs converge to the same spin state."""
    total = np.asarray(mf.init_guess_by_minao(mol))
    total = total.sum(axis=0) if total.ndim == 3 else total
    overlap = mol.intor_symmetric('int1e_ovlp')
    alpha, beta = 0.5 * total, 0.5 * total
    for (_, _, start, stop), moment in zip(mol.aoslice_by_atom(), spin_populations):
        atom = np.s_[start:stop, start:stop]
        electrons = float(np.sum(total[atom] * overlap[atom]))
        share = float(np.clip(moment / electrons, -1.0, 1.0)) if electrons > 1e-8 else 0.0
        alpha[atom] *= 1.0 + share
        beta[atom] *= 1.0 - share
    return alpha, beta


def compare_energy(result, xc_mapping):
    from pyscf import gto, dft, scf
    s = result['settings']
    if not has_pyscf_reference(s['xc_functional']):
        raise ValueError(f"PySCF does not have {s['xc_functional']}, so there is nothing to compare with.")
    ours = result['dft']
    polarized = open_shell.is_polarized(ours)
    # The spin state PyFock ended with; which of the two spins has more electrons makes no difference.
    unpaired = ours.nalpha - ours.nbeta if polarized else 0
    mol = gto.Mole()
    mol.stdout = sys.stdout  # PySCF keeps the stream of its first import otherwise, which may be another calculation's log
    mol.build(atom='\n'.join(s['xyz_content'].strip().splitlines()[2:]), charge=int(s.get('charge', 0)), spin=abs(unpaired),
              basis=s['basis_set'], cart=not s['use_sao_basis'], verbose=4)
    if s['xc_functional'] == 'HF':
        mf = scf.UHF(mol) if polarized else scf.RHF(mol)
    else:
        mf = dft.UKS(mol) if polarized else dft.RKS(mol)
    if density_fitting(s):
        mf = mf.density_fit(auxbasis=s['auxbasis'])
    if s['xc_functional'] != 'HF':
        mf.xc = xc_mapping[s['xc_functional']]
        mf.grids.level = s['grid_level']
    mf.level_shift = float(s.get('level_shift') or 0.0)
    mf.conv_tol = s['conv_crit']
    mf.max_cycle = s['max_iterations']
    if polarized:
        start = _pyscf_spin_start(mf, mol, np.asarray(ours.atomic_spin_populations) * (-1 if unpaired < 0 else 1))
    else:
        start = mf.init_guess_by_1e(mol)
    energy = mf.kernel(dm0=start)
    return dict(energy=energy, converged=mf.converged)


def build_input_script(result, use_gpu=False):
    s = result['settings']
    dispersion = s.get('dispersion')
    fitted = density_fitting(s)
    polarized = open_shell.spin_settings(s)['spin_polarized']
    xc = XC_FUNCTIONALS.get(s['xc_functional'], s['xc_functional'])
    extra = ''
    if dispersion:
        extra += f', dispersion={dispersion["method"]!r}'
    if use_gpu:
        extra += ', use_gpu=True'
    if fitted:
        auxbasis_lines = f'''# Load the auxiliary basis used to accelerate integrals through density fitting.
auxbasis = Basis(mol, {{"all": Basis.load(mol=mol, basis_name={s['auxbasis']!r})}})'''
    else:
        auxbasis_lines = '''# No density fitting: exact four-center integrals, which need no auxiliary basis.
auxbasis = None'''
    xc_note = '' if isinstance(xc, str) else (
        f'\n# {s["xc_functional"]} is given by its LibXC ID{"s" if len(xc) > 1 else ""}; PyFock evaluates it with pylibxc '
        '(conda install -c conda-forge pylibxc).')

    mol_options = open_shell.mol_options(s)
    mol_arguments = ''.join(f', {name}={value!r}' for name, value in mol_options.items())
    mol_note = '' if not mol_options else ' Its charge and its spin state (multiplicity 2S+1) belong to it.'
    spin_notes = {
        'spin_polarized': 'Separate alpha and beta orbitals' + (
            ' also for this singlet' if s.get('multiplicity') == 1 else '; without a multiplicity, the SCF finds the number of unpaired electrons'),
        'atomic_moments': 'Unpaired electrons of every atom in the starting density (negative: beta spin)',
        'level_shift': 'Raises the empty orbitals (Ha) while the SCF iterates; the converged energy does not contain it',
        'damping': 'Fraction of the previous density that is kept in the first iterations',
    }
    dft_lines = ''.join(f'# {spin_notes[name]}\ndft.{name} = {value!r}\n' for name, value in open_shell.dft_options(s).items())
    if polarized:
        scf_lines = '''# Run the spin-polarized SCF: total energy and the density matrices of the alpha and beta electrons.
energy, dmat_alpha, dmat_beta = dft.scf()
dmat = dmat_alpha + dmat_beta
print("Total energy (Ha):", energy)
print("Multiplicity:", abs(dft.nalpha - dft.nbeta) + 1, "with", dft.nalpha, "alpha and", dft.nbeta, "beta electrons")
print("<S^2>:", dft.S2)
print("Mulliken charges:", dft.atomic_charges)
print("Mulliken spin populations:", dft.atomic_spin_populations)
'''
    else:
        scf_lines = '''# Run SCF to obtain the total energy and density matrix.
energy, dmat = dft.scf()
print("Total energy (Ha):", energy)
'''

    xyz_text = s['xyz_content'].strip().replace('\\', '\\\\').replace('"', '\\"')
    script = f'''# PyFock calculation generated by PyFock GUI
import os

# Set the CPU core count here; all thread settings below use this value.
ncores = {s['ncores']}

# Configure thread limits before importing PyFock and its numerical libraries.
os.environ["OMP_NUM_THREADS"] = str(ncores)
os.environ["OPENBLAS_NUM_THREADS"] = str(ncores)
os.environ["MKL_NUM_THREADS"] = str(ncores)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(ncores)
os.environ["NUMEXPR_NUM_THREADS"] = str(ncores)

from pyfock import Basis, Mol, DFT

# XYZ coordinates
xyz_content = """
{xyz_text}
""".strip() + "\\n"

# Save XYZ to file
with open("molecule.xyz", "w") as handle:
    handle.write(xyz_content)

# Create the molecule from the XYZ coordinates.{mol_note}
mol = Mol(coordfile="molecule.xyz"{mol_arguments})
# Load the orbital basis for all atoms; it represents the molecular orbitals.
basis = Basis(mol, {{"all": Basis.load(mol=mol, basis_name={s['basis_set']!r})}})

{auxbasis_lines}

# Create the DFT object with the chosen functional, native grid level, and initial guess.{xc_note}
dft = DFT(mol, basis, auxbasis, xc={xc!r},
          gridsLevel={s['grid_level']}, dmat_guess_method={s['initial_guess']!r}{extra})
dft.isDF = {fitted!r}
dft.conv_crit = {s['conv_crit']!r}
dft.max_itr = {s['max_iterations']}
dft.ncores = ncores
dft.sao = {s['use_sao_basis']!r}
dft.save_ao_values = True
{dft_lines}
{scf_lines}'''
    if dispersion:
        script = script.replace('dft.save_ao_values = True\n', f'''dft.save_ao_values = True
# DFT-D3 dispersion (needs: pip install dftd3), added to the energy after the SCF
dft.dispersion_version = {dispersion["version"]!r}
dft.dispersion_atm = {bool(dispersion["atm"])!r}
''', 1)
        script += 'print("D3 dispersion energy (Ha):", dft.Edisp)\n'
    if use_gpu:
        gpu_note = '''# use_gpu=True runs the SCF on an NVIDIA GPU and needs CuPy (e.g. pip install cupy-cuda12x).
# Without CuPy or a GPU, PyFock prints a note and runs on the CPU; dft.use_gpu tells what ran.
''' + ('# Spin-polarized calculations run on the CPU in any case for now.\n' if polarized else '')
        script = script.replace('from pyfock import Basis, Mol, DFT\n', f'from pyfock import Basis, Mol, DFT\n\n{gpu_note}', 1)
        script += 'print("Ran on the GPU:", dft.use_gpu)\n'
    modules = [name for name, kind in (('Charges', 'charges'), ('Localization', 'localize'), ('Utils', 'cube'))
               if any(action['kind'] == kind for action in result['actions'])]
    if modules:
        script += f"\nfrom pyfock import {', '.join(modules)}\n"
    for action in result['actions']:
        if action['kind'] == 'forces':
            response, note = '', ''
            if s['xc_functional'] in GRID_RESPONSE_FUNCTIONALS:
                response, note = ', grid_response=True', ' (SCAN needs the response of the grid)'
            script += f'''\n# Forces from the converged SCF result{note}
from pyfock import DFT_Grad
forces = DFT_Grad(dft{response}).calculate()["forces"]
print("Forces (Ha/Bohr):", forces)
'''
        elif action['kind'] == 'dipole':
            script += '''\n# Dipole from the existing density matrix
from pyfock import Integrals
dipole_matrix = Integrals.dipole_moment_mat_symm(basis)
dipole = mol.get_dipole_moment(dipole_matrix, dmat)
print("Dipole (Debye):", dipole * 2.541746473)
'''
        elif action['kind'] in ('charges', 'localize'):
            script += analysis.script_lines(action, polarized)
        elif action['kind'] == 'cube':
            orbital, resolution = action['orbital'], action['resolution']
            script += '\n'
            if orbital is None:
                script += f'Utils.write_density_cube(mol, basis, dmat, "density_{resolution}.cube", nx={resolution}, ny={resolution}, nz={resolution}, ncores=dft.ncores)\n'
            elif orbital == open_shell.SPIN_DENSITY:
                script += f'''# Spin density: alpha minus beta electrons
Utils.write_density_cube(mol, basis, dmat_alpha - dmat_beta, "{open_shell.cube_filename(orbital, resolution)}",
                         nx={resolution}, ny={resolution}, nz={resolution}, ncores=dft.ncores, quantity="spin density")
'''
            else:
                if analysis.is_localized(orbital):
                    key, spin, number = analysis.split_id(orbital)
                    column = f'{analysis.script_variable(key, spin)}[:, {number - 1}]'
                else:
                    spin, index = open_shell.split(orbital)
                    column = f"dft.mo_coefficients{'' if spin is None else '_' + spin}[:, {index}]"
                script += f'''coefficients = {column}
if dft.sao:
    coefficients = basis.cart2sph_basis().T @ coefficients
Utils.write_orbital_cube(mol, basis, coefficients, "{open_shell.cube_filename(orbital, resolution)}", nx={resolution}, ny={resolution}, nz={resolution}, ncores=dft.ncores)
'''
        elif action['kind'] == 'comparison':
            fit = f'.density_fit(auxbasis={s["auxbasis"]!r})' if fitted else ''
            guess = 'PyFock\'s spin populations as the start' if polarized else 'core initial guess'
            method = ('scf.UHF' if polarized else 'scf.RHF') if s['xc_functional'] == 'HF' else ('pyscf_dft.UKS' if polarized else 'pyscf_dft.RKS')
            charge = f', charge={s["charge"]}' if s.get('charge') else ''
            spin = ', spin=abs(dft.nalpha - dft.nbeta)' if polarized else ''
            script += f'''\n# Optional PySCF energy reference ({guess})
from pyscf import gto, dft as pyscf_dft, scf
reference_mol = gto.M(atom="molecule.xyz", basis={s['basis_set']!r}, cart={not s['use_sao_basis']!r}{charge}{spin})
mf = {method}(reference_mol){fit}
'''
            if s['xc_functional'] != 'HF':
                script += f'mf.xc = {action["xc"]!r}\nmf.grids.level = {s["grid_level"]}\n'
            if s.get('level_shift'):
                script += f'mf.level_shift = {float(s["level_shift"])!r}\n'
            script += f'mf.conv_tol = {s["conv_crit"]!r}\nmf.max_cycle = {s["max_iterations"]}\n'
            if polarized:
                script += '''# Atomic densities, divided between the spins as in PyFock's result, lead PySCF to the same spin state.
start = mf.init_guess_by_minao(reference_mol)
start = start.sum(axis=0) if start.ndim == 3 else start
overlap = reference_mol.intor_symmetric("int1e_ovlp")
start_alpha, start_beta = start / 2, start / 2
majority = 1 if dft.nalpha >= dft.nbeta else -1
for (_, _, first, last), moment in zip(reference_mol.aoslice_by_atom(), dft.atomic_spin_populations):
    share = majority * moment / (start[first:last, first:last] * overlap[first:last, first:last]).sum()
    share = max(-1.0, min(1.0, share))
    start_alpha[first:last, first:last] *= 1 + share
    start_beta[first:last, first:last] *= 1 - share
print("PySCF energy (Ha):", mf.kernel(dm0=(start_alpha, start_beta)))
'''
            else:
                script += 'print("PySCF energy (Ha):", mf.kernel(dm0=mf.init_guess_by_1e(reference_mol)))\n'
    return script
