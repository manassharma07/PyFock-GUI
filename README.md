# PyFock GUI - Interactive DFT Calculations in Your Browser

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pyfock.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyFock](https://img.shields.io/badge/PyFock-0.3.1%2B-orange.svg)](https://github.com/manassharma07/PyFock)
[![Website](https://img.shields.io/badge/Website-pyfock.bragitoff.com-2f6db3.svg)](https://pyfock.bragitoff.com)
[![Docs](https://img.shields.io/badge/Docs-pyfock--docs.bragitoff.com-2f6db3.svg)](https://pyfock-docs.bragitoff.com)

A modern, interactive web interface for [PyFock](https://github.com/manassharma07/PyFock), a pure Python Gaussian-basis DFT code with Numba JIT acceleration, density fitting, and optional CUDA acceleration through CuPy.

![PyFock GUI Banner](https://raw.githubusercontent.com/manassharma07/PyFock/main/logo_crysx_pyfock.png)

## Live Demo

Try PyFock GUI instantly without local installation:

- Primary: [https://pyfock.streamlit.app](https://pyfock.streamlit.app)
- Alternative: [https://pyfock-gui.bragitoff.com](https://pyfock-gui.bragitoff.com)
- HuggingFace: [https://manassharma07-pyfock-gui.hf.space/](https://manassharma07-pyfock-gui.hf.space/)

**Video tour** (2:36, with sound): [media/pyfock-gui-walkthrough.mp4](https://github.com/manassharma07/PyFock-GUI/blob/main/media/pyfock-gui-walkthrough.mp4) shows a B3LYP/def2-SVP calculation, the electron density, orbitals, forces, the dipole moment, a geometry optimization and atomic charges.

## Features

### Computational Capabilities

Run Kohn-Sham DFT and HF calculations with density fitting (RI, on by default; switch it off under *Advanced* to use exact four-center integrals), DIIS convergence, selectable CAO/SAO basis representation, native PyFock grids (levels 0–5), selectable SANO or core initial guesses, and optional DFT-D3 dispersion (BJ or zero damping, optional three-body term).

A **GPU** switch writes the downloadable scripts for an NVIDIA GPU (`use_gpu=True`). Calculations inside the app use the GPU only where CuPy finds one; otherwise (as on the hosted app) they run on the CPU and the results say so.

The **FDE and subsystem DFT** page splits a molecular cluster into fragments: frozen-density embedding solves an active fragment in the frozen density of the rest (with optional freeze-and-thaw cycles, a different environment functional and a downloadable embedding potential), and subsystem DFT relaxes all fragments together. Both offer the kinetic-energy functionals PyFock implements, the Harris step, and a Kohn–Sham calculation of the whole system for comparison. They use spherical atomic orbitals (SAO) by default, and offer the LDA, GGA, meta-GGA and global hybrid functionals PyFock implements itself.

### Radicals, Triplets and Ions

The Home page runs spin-polarized calculations (UKS, or UHF with HF) next to closed-shell ones. Set the **Charge** and the **Spin state** of the molecule:

- *Automatic*: a singlet or a doublet, whichever the number of electrons allows, and the ground state of a single atom;
- a multiplicity you choose (doublet, triplet, quartet, …);
- a spin-polarized singlet, for antiferromagnetic coupling and stretched bonds; give *starting moments* on the atoms (for example `1, -1`) to break the symmetry between the spins;
- *Found by the SCF*, which leaves the multiplicity free. A geometry optimization finds it for the starting structure and keeps it along the path.

The results then include ⟨S²⟩ with a note on spin contamination, Mulliken charges and spin populations, the levels of both spins side by side, α and β orbitals, and the spin density in the 3D view (red where α and blue where β electrons prevail). Forces, geometry optimization, dipole moments and the downloadable scripts work as for closed shells. A **level shift** and **damping** under *Advanced* help an SCF that oscillates. Spin-polarized calculations run on the CPU, and the FDE and subsystem DFT page needs closed-shell fragments.

### Atomic Charges, Bonds and Lone Pairs

Two analyses explain a finished calculation in chemical terms. Tick **Charges** or **Bonds & lone pairs** under *Also compute after the SCF*, or compute them later in the tabs of the same names; neither repeats the SCF.

- **Charges**: which atoms are electron-rich or electron-poor, by the methods of Mulliken, Löwdin and Bader (QTAIM), side by side in one table, as a chart, and written on the atoms in the 3D view. Open shells also get the spin population of every atom.
- **Bonds & lone pairs**: localized orbitals (Pipek–Mezey, Boys or Edmiston–Ruedenberg), which look like the bonds and lone pairs of a Lewis structure. Each one is named, for example *O1–C2 π bond*, *Lone pair on O1* or *Unpaired electron on C1*, with the atoms it sits on and its spread. Select a row to draw that orbital, or draw them all; numbers in the 3D view mark their centres. The names are the GUI's reading of where an orbital sits and how it is shaped, so look at the picture when a case is unusual.

Every result goes into the results JSON, CSV tables, the output log, the history and the downloaded script, which repeats the analysis with PyFock alone. The theory is in PyFock's documentation on [atomic charges](https://pyfock-docs.bragitoff.com/guide/charges-and-dipoles.html#atomic-charges) and [localized orbitals](https://pyfock-docs.bragitoff.com/guide/localized-orbitals.html).

### XC Functionals

The Home page offers these functionals; the names are searchable in the dropdown:

- HF
- LDA: LDA (Slater + VWN), SPW, SPWMOD, SPZ, SPZMOD
- GGA: PBE, PBESOL, RPBE, PW91, BP86, BLYP
- meta-GGA: R2SCAN, SCAN, TPSS, M06L, TASK; R2SCAN01, REVTPSS, M11L, MN12L *
- Global hybrids: B3LYP, B3LYP5, PBE0, TPSSh, TPSS0, SCAN0, R2SCANh, R2SCAN0, R2SCAN50
- Range-separated hybrids: CAM-B3LYP, LC-BLYP, wB97, wB97X, wB97X-D, wB97X-D3; LC-wPBE, CAM-QTP01, HSE06 *
- With VV10 nonlocal correlation: VV10, SCAN-VV10, B97M-V, wB97X-V, wB97M-V
- With rVV10 nonlocal correlation: rVV10, SCAN-rVV10, R2SCAN-rVV10, B97M-rV, wB97X-rV, wB97M-rV
- Machine-learned: Skala-1.1 (needs PyTorch and, to download the model on first use, `huggingface_hub`)

Functionals marked * are evaluated by LibXC and need `pylibxc` (`conda install -c conda-forge pylibxc=7.0.0`; PyFock cannot use HSE06, LC-wPBE and CAM-QTP01 from version 7.2); all others are PyFock's own. Functionals whose library is missing are left out of the dropdown. wB97X-D and wB97X-D3 are computed without their empirical dispersion term; for wB97X-D3, switching on D3 dispersion adds it. The **XC grid evaluation** page compares PyFock's own functionals (for hybrids, their semilocal part) with LibXC point by point.

### Visualization

Interactive 3D structure viewing with a small built-in WebGL viewer (`mol_viewer.py` and `mol_viewer_frontend/index.html`, no JavaScript libraries) that follows the light or dark theme and needs no internet connection. Forces, the dipole, orbital and density surfaces and geometry-optimization trajectories share one view, with buttons for display style, labels, layers, surfaces (live isovalue and opacity), frames (step, scrub, play), spin, reset, PNG and XYZ export. Clicking atoms measures distances, angles and dihedrals; on the Home page selected atoms can also be deleted or replaced by another element (with undo), and the edited structure becomes the molecule.

### Geometry Optimization

Choose **Optimize geometry** as the task on the Home page to couple PyFock energies and forces to ASE optimizers including BFGS, BFGSLineSearch, LBFGS, LBFGSLineSearch, FIRE, FIRE2, GPMin, MDMin, and ODE12r. Progress is shown live; afterwards the optimized structure becomes the molecule, its energy and any requested properties are computed there, the forces of the last step appear in the Forces tab (and in the run folder's `forces.csv` when run locally), and the 3D view holds the whole path with per-frame forces. The Optimization tab shows the convergence history and exports the final structure (XYZ, extXYZ), the full trajectory as extXYZ with energy and forces at every frame, and a reproduction script. The hosted app limits each run to 10 optimization cycles and 120 basis functions; run locally, the GUI has no such limits.

### Input/Output

Choose from preconfigured example molecules, paste or upload XYZ coordinates, or import a compound from PubChem by name, CID or SMILES (its 3D conformer, or a rough 3D structure lifted from the 2D drawing when PubChem has no conformer; needs internet access). The GUI can download HOMO, LUMO, density cube files, and a generated Python script that reproduces the PyFock calculation.

### Projects on Your Own Computer

Run locally, the Home page works like a desktop program. Every calculation belongs to a **project**, a folder on disk (by default `PyFock Projects` in your Documents folder), and the page opens the project you used last, or `Scratch` the first time. The **Projects** menu creates a project with the name you choose, opens another one (also any project folder copied from elsewhere), and changes the projects folder.

- **Nothing is lost or overwritten.** Each calculation gets its own numbered run folder (`runs/001_SCF_PBE_def2-SVP`, `runs/002_Opt_…`) with its input script, output log, structure, results, density matrix, orbital energies, forces, atomic charges, localized orbitals, cube files and, for an optimization, the whole trajectory. Closing the browser or the GUI keeps everything; reopening the project brings back its molecule, settings, results and the History of all runs.
- **Asked before repeating a calculation.** Pressing Run for a structure and settings that a run already has shows which run did it (date, energy, PyFock version), with the choices to show that run, add only the properties it lacks, run it again as a new run, or cancel. Results come back by themselves whenever the page has a run's structure and settings; selecting a run under History makes its structure and settings the page's.
- **A queue in the background.** Calculations run as separate processes, so the page stays responsive, closing the tab does not stop them, and a crash cannot take the GUI down. The sidebar lists running and waiting calculations (stop or cancel them there) and sets how many run at once; the others wait. A finished calculation starts the next one itself, even when no browser is open. The page follows progress live and shows the results when the run ends.
- **Files open where they belong.** The Data tab lists every file of the run. Structures (`.xyz`, `.extxyz`) and cube files open in the GUI's own 3D viewer; scripts, logs and JSON open in this computer's text editor (TextEdit, Notepad, your Linux editor, or VS Code if you choose it in the sidebar), never executed; CSV tables open in the spreadsheet program; any file can be shown in Finder, File Explorer or the file manager. These buttons appear only to a browser on the same computer and only work inside the projects folder.
- **A warning before closing the tab.** The browser asks before the tab is closed or reloaded (calculations continue in any case).

`PYFOCK_GUI_PROJECTS_DIR` and `PYFOCK_GUI_DATA_DIR` set the projects folder and the GUI's own data folder (settings, recent projects and the queue; by default in `~/Library/Application Support`, `%APPDATA%` or `~/.local/share`). The FDE page and the teaching pages still run in the page and offer downloads.

### Key Advantages

PyFock is 100% pure Python, including molecular integral evaluation, with Numba JIT acceleration, density fitting with Cauchy-Schwarz screening, near-quadratic scaling for Coulomb terms, and optional GPU support.

## Quick Start

### Option 1: Use Online

Visit one of the live demo URLs above. No local setup is required.

### Option 2: Install on Your Computer

With Python 3.11 or newer:

```bash
pip install pyfock-gui
```

Then start it from any folder:

```bash
pyfock-gui
```

The GUI opens in a window of its own. The first start after installing can take a minute; later ones take a few seconds. Closing the window stops the GUI; calculations started on the Home page continue, and their results are there the next time.

- `pyfock-gui --browser` opens it in your browser instead. This also happens by itself where no window can be opened.
- **Linux**: the window needs Qt, which `pip install "pyfock-gui[qt]"` adds (or GTK with WebKitGTK from your distribution).
- **GPU**: also install the CuPy package for your CUDA version, for example `pip install cupy-cuda12x`.
- **Update**: `pip install --upgrade pyfock-gui pyfock`.

It runs only on your computer: the server behind the window answers to no other machine.

### Option 3: Run from the Source Code

```bash
git clone https://github.com/manassharma07/PyFock-GUI.git
cd PyFock-GUI
pip install -e .
streamlit run Home.py
```

The app opens in your browser at `http://localhost:8501`. `pyfock-gui` works here too.

## Usage Guide

### Basic Workflow

Select an example molecule or paste custom XYZ coordinates, and set its charge and spin state (a neutral molecule with paired electrons needs neither). Choose the basis set, auxiliary basis, XC functional, convergence settings, and CAO or SAO representation. For DFT functionals, choose a native PyFock grid level from 0 (coarsest) to 5 (finest), with level 3 as the default. Choose SANO (default) or core for the initial density guess; both are generated by PyFock. These settings are also available for geometry optimization and included in downloaded scripts. The defaults are 20 SCF iterations and SAO representation, with B3LYP/def2-TZVP on your own computer and LDA/sto-3g on the hosted app.

1. Run SCF with your chosen settings.
2. Inspect energy decomposition, convergence, HOMO-LUMO gap, orbital energies, and density matrix; view or download the input script and output log.
3. Request forces, a dipole moment with a 3D direction plot, atomic charges, bonds and lone pairs, or MO/density cubes. Results stay in the current Streamlit session, so these actions and display changes do not rerun the original SCF.
4. Download the updated script, which includes only successfully requested follow-up calculations, using the original SCF settings. A new successful SCF replaces the saved results and clears previous properties and cubes.

Forces and geometry optimizations use PyFock's analytical gradients, which cover every functional offered, with or without density fitting, and need a converged SCF. For SCAN and the functionals built on it, the forces include the response of the integration grid, without which they are wrong. The GUI never falls back to finite-difference forces. Changing any initial DFT setting clears the previous SCF results, input script, output log, and derived properties; run SCF again to obtain results for the new settings. Display-only changes retain saved results. Reloading or closing the session loses the saved calculation.

The Home page, **DFT using PyFock**, is built around one interactive 3D view: setup sits beside the view, and results are in tabs (Summary, Optimization, Orbitals, Bonds & lone pairs, Charges, Spin, Convergence, Forces, Dipole, Data, History, Learn). Properties can be computed in the same run as the SCF, energies shown in several units, orbitals picked on a clickable level diagram, runs compared in a session history, and everything a calculation produced (input script, output log, structures, results JSON, density matrix, orbital energies, forces, atomic charges, localized orbitals, cube files and the optimization that led to the structure) downloaded as one ZIP from the Data tab; the Learn tab explains the theory behind each step. The page works on desktops, tablets and phones.

For a geometry relaxation, choose **Optimize geometry** under *3 · Run*, pick an ASE optimizer and the maximum-force criterion, and start the run. Properties ticked under *Then compute at the optimized structure* are computed after the relaxation; **Restore starting structure** in the Optimization tab brings the original structure back.

### Example Calculation

```python
from pyfock import Basis, Mol, DFT

mol = Mol(coordfile='water.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='sto-3g')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dftObj = DFT(mol, basis, auxbasis, xc='PBE', gridsLevel=3, dmat_guess_method='sano')
dftObj.conv_crit = 1e-6
dftObj.max_itr = 20
dftObj.sao = True

energy, dmat = dftObj.scf()
print(f"Total Energy: {energy:.8f} Ha")
```

## Important Notes

### JIT Compilation

PyFock uses Numba JIT compilation. The first calculation in a fresh Python session can be slower while kernels compile; subsequent calculations are usually much faster.

The hosted app skips most of this compilation: `numba_cache/` holds the PyFock kernels the GUI uses, precompiled for Linux x86_64 with the Python, PyFock and Numba versions pinned in `environment.yml`, and `numba_kernel_cache.py` installs them at startup (the sidebar says whether they loaded). They are used only with exactly those versions. Locally, or with other versions, the app compiles on first use as usual. After changing those pins, rebuild the cache on an x86_64 Linux machine with `bash numba_cache/build_cache.sh` and commit `numba_cache/`.

### System Limits

The hosted app runs on a small shared machine, so it uses one CPU core and limits calculations to 120 basis functions (40 on the Molecular Integrals page), 50 SCF iterations and 10 geometry optimization cycles. It runs three calculations of all visitors at a time; further ones wait in line, with a message that shows their place, and start by themselves.

Run locally, the GUI detects that it is not on Streamlit Community Cloud, keeps every calculation in a project (see *Projects on Your Own Computer*) and lifts all of these limits; how far you can go then depends on your memory, CPU/GPU and basis size. A **CPU cores** slider appears in the sidebar (default: the machine's physical cores) and applies to every page and to the downloaded scripts. To force either behavior, set `PYFOCK_GUI_MODE=hosted` (keep the limits, e.g. on a public server of your own) or `PYFOCK_GUI_MODE=local` before `streamlit run Home.py`. The `pyfock-gui` command always runs in local mode unless you set the variable.

### Recommended Settings

Use `sto-3g` with small molecules for quick tests. Use `6-31G`, `cc-pvDZ`, `def2-SVP`, or `def2-TZVP` locally for larger or more accurate calculations.

## Example Molecules

The GUI includes these preconfigured molecules:

| Molecule | Atoms | Description |
|----------|-------|-------------|
| Water | 3 | Quick test system |
| Acetone | 10 | Carbonyl-containing molecule |
| Tetrahydrofuran | 13 | Cyclic ether |
| Pyrrole | 10 | Aromatic heterocycle |
| Dimethyl ether | 9 | Ether |
| Benzene | 12 | Aromatic ring |
| Carbon dioxide | 3 | Linear molecule |
| Hydrogen peroxide | 4 | Peroxide linkage |
| Formic acid | 5 | Small carboxylic acid |
| Hydrogen sulfide | 3 | Sulfur analogue of water |
| AgCl | 2 | Silver chloride diatomic |
| AuCl | 2 | Gold chloride diatomic |
| Cd dimer | 2 | Cadmium dimer |

and these open-shell ones, which bring their charge and spin state along (also as XYZ files in `structures/`):

| Molecule | Atoms | Spin state |
|----------|-------|------------|
| Oxygen (triplet) | 2 | Triplet ground state |
| Methyl radical | 4 | Doublet, planar |
| Allyl radical | 8 | Doublet; negative spin density on the middle carbon |
| Methylene (triplet) | 3 | Triplet ground state |
| Hydroxyl radical | 2 | Doublet |
| Nitric oxide | 2 | Doublet |
| Nitrogen dioxide | 3 | Doublet |
| Water cation | 3 | Doublet, charge +1 |
| Nitrogen atom | 1 | Quartet ground state |
| Chromium oxide | 2 | Multiplicity found by the SCF (use PBE and def2-SVP for the quintet ground state) |
| Stretched hydrogen | 2 | Broken-symmetry singlet, starting moments 1, -1 |

Custom XYZ input is also supported.

## Performance Highlights

### CPU Performance

PyFock uses Numba, NumPy, NumExpr, SciPy, and Joblib to achieve efficient pure-Python DFT calculations, with near-quadratic scaling for density-fitted Coulomb terms and strong multicore CPU support.

### GPU Acceleration

PyFock supports CUDA acceleration through CuPy and Numba. Current project materials report up to 24x speedup on an A100 GPU versus a 4-core CPU, with single-GPU calculations demonstrated for systems with thousands of basis functions.

## Technical Details

### Supported Methods

- RHF/RIHF through the HF functional option
- Kohn-Sham DFT with density fitting, or with exact four-center integrals
- Spin-polarized (unrestricted) HF and Kohn-Sham DFT for open shells, with a fixed or a free multiplicity
- Global and range-separated hybrids, and VV10/rVV10 nonlocal correlation
- Mulliken, Löwdin and Bader charges; Pipek–Mezey, Boys and Edmiston–Ruedenberg localized orbitals
- DIIS-accelerated SCF, with an optional level shift and damping
- CAO and SAO basis representations

### Basis Sets

`sto-3g`, `sto-6g`, `3-21G`, `4-31G`, `6-31G`, `6-31+G`, `6-31++G`, `cc-pvDZ`, `def2-SVP`, `def2-TZVP`

The auxiliary basis follows the functional, as in PyFock: `def2-universal-jkfit` for HF and hybrids, whose exact exchange is fitted too, and `def2-universal-jfit` otherwise. An auxiliary basis you type yourself is kept.

## Technology Stack

Backend powered by [PyFock](https://github.com/manassharma07/PyFock). Frontend built with [Streamlit](https://streamlit.io/). Molecular visualization uses the GUI's own dependency-free WebGL viewer (`mol_viewer.py`, `mol_viewer_frontend/`). Molecules can be imported from [PubChem](https://pubchem.ncbi.nlm.nih.gov/). D3 dispersion uses [simple-dftd3](https://github.com/dftd3/simple-dftd3) through PyFock. Structure parsing uses [ASE](https://wiki.fysik.dtu.dk/ase/).

## Documentation

PyFock Website: [https://pyfock.bragitoff.com](https://pyfock.bragitoff.com)  
PyFock Documentation: [https://pyfock-docs.bragitoff.com](https://pyfock-docs.bragitoff.com)  
PyFock GitHub: [https://github.com/manassharma07/PyFock](https://github.com/manassharma07/PyFock)  
PyPI Package: [https://pypi.org/project/pyfock/](https://pypi.org/project/pyfock/)

## Releasing a New Version

The hosted app and the pip package are built from the same files. The hosted app runs `Home.py` from this repository with `environment.yml`, and updates when you push. The pip package is described by `pyproject.toml`, which takes the pages, modules and structures from where they are, and updates only when you upload it to PyPI:

1. Raise `version` in `pyproject.toml` (PyPI never accepts the same version twice), and `pyfock>=` there together with `REQUIRED_PYFOCK` in `gui_common.py` when the GUI needs a newer PyFock.
2. Build it: `rm -rf dist && uv build`
3. Upload it with your PyPI token: `uv publish`

Do not commit a `uv.lock`: Streamlit Community Cloud would use it instead of `environment.yml`.

## Contributing

Contributions are welcome. Please submit a pull request or open an issue to discuss major changes.

## Citation

If you use PyFock or PyFock GUI in your research, please cite:

```bibtex
@article{sharma2026pyfock,
  title        = {PyFock: A Just-In-Time Compiled Gaussian Basis DFT Python Code for CPU and GPU Architectures},
  author       = {Sharma, Manas and Sierka, Marek},
  journal = {The Journal of Physical Chemistry A},
  year = {2026},
  month = {08},
  issn = {1089-5639},
  doi = {10.1021/acs.jpca.6c03727},
  url = {https://doi.org/10.1021/acs.jpca.6c03727},
  eprint = {https://pubs.acs.org/jpcafh/article-pdf/doi/10.1021/acs.jpca.6c03727/67108190/acs.jpca.6c03727.pdf},
}
```

## Author

**Manas Sharma**
Website: [manas.bragitoff.com](https://manas.bragitoff.com)
LinkedIn: [manassharma07](https://www.linkedin.com/in/manassharma07)
Contact: Via GitHub issues

## Support

If you find this project useful:

- Star the [PyFock](https://github.com/manassharma07/PyFock) repository
- Star this [PyFock GUI](https://github.com/manassharma07/PyFock-GUI) repository
- Share with colleagues and students
- Report bugs and request features

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Acknowledgments

Thanks to the PyFock development team, Streamlit community, and all contributors and users.

---

**Made with care by PhysWhiz**

*Pure Python - Numba JIT - GPU Ready*

[Try Now](https://pyfock.streamlit.app) | [Website](https://pyfock.bragitoff.com) | [Documentation](https://pyfock-docs.bragitoff.com) | [Issues](https://github.com/manassharma07/PyFock-GUI/issues)
