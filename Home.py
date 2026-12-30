"""DFT using PyFock: the PyFock GUI's main page, built around one interactive 3D view.

Molecules come from the examples, pasted or uploaded XYZ, or PubChem, and can be edited in the
3D view (select, delete, replace atoms; measure distances, angles and dihedrals). One run either
computes the energy (single point) or optimizes the geometry with ASE and then computes the
energy at the optimized structure; properties (forces, dipole, orbitals, density)
can be added in the same run or later. Forces, the dipole, orbital and density surfaces and the
optimization trajectory all appear in the same viewer. Atomic charges and localized orbitals (bonds
and lone pairs) come from the finished SCF too (analysis.py). Ions, radicals, triplets and other open
shells run with separate orbitals for both spins (open_shell.py). Options include D3 dispersion
and a GPU switch whose input scripts run on a GPU even where this server has none.
"""
import numba_kernel_cache  # noqa: F401  (must run before numba/pyfock are imported)

import io
import json
import math
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ase.io import read as ase_read
from plotly.subplots import make_subplots

import analysis
import mol_viewer
import open_shell
from calculation_workflow import cpu_reason, density_fitting, dftd3_available, functional_needs, gpu_status
from dft_options import (
    BASIS_INFO, BASIS_SETS, D3_DAMPING, D3_DAMPING_LABELS, EXAMPLE_MOLECULE_CHOICES, EXAMPLE_MOLECULES,
    EXAMPLE_SPIN_STATES, DEFAULT_AUXBASIS_SETS, FUNCTIONAL_INFO, OPEN_SHELL_MOLECULES, XC_FUNCTIONALS, d3_method, default_auxbasis,
    has_nonlocal_correlation,
)
import deployment
import local_mode
import projects
from geometry_optimization import MAX_OPTIMIZATION_CYCLES, OPTIMIZER_HELP, OPTIMIZERS, build_reproduction_script, final_forces
from gui_common import DOCS_URL, PYFOCK_ICON, WEBSITE_URL, calculation_turn, page_title, render_sidebar
from shared_server import capture_output

st.set_page_config(
    page_title="DFT using PyFock · PyFock GUI",
    page_icon=str(PYFOCK_ICON),
    layout="wide",
    menu_items={"About": "PyFock GUI - A web interface for PyFock, a pure Python DFT code with Numba JIT acceleration"},
)
render_sidebar()

GUI_GITHUB_URL = "https://github.com/manassharma07/PyFock-GUI"
HARTREE_IN = {"Ha": 1.0, "eV": 27.211386245988, "kcal/mol": 627.5094740631, "kJ/mol": 2625.4996394799}
HA_TO_EV = HARTREE_IN["eV"]
AU_TO_DEBYE = 2.541746473
HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / 0.529177210903
VIEWER_HEIGHT = 540
MIN_DIPOLE_ARROW = 1e-3              # Debye; a smaller dipole is numerical noise, so its direction means nothing
MIN_FORCE_ARROW = 1e-3               # eV/Å, the tightest target of the geometry optimizer; smaller forces get no arrow
FULL_FORCE_ARROW = 0.1               # eV/Å, its loosest target; the arrows shrink when every force is smaller than this
MAX_VIEWER_SURFACES = 6              # always kept in the 3D view; more while they are small enough to send to the browser
MAX_VIEWER_POINTS = 1_500_000
MAX_LOCALIZED_CUBES = 40             # "Draw all"
LABELLED_ATOMS = 60                  # larger molecules start with the charges hidden in the 3D view
NEGATIVE_CHARGE, POSITIVE_CHARGE = "#e45756", "#4c78a8"  # as in maps of the electrostatic potential: red is electron-rich
CHARGE_CHIPS = {-1: "#c23b3b", 0: "#5f6368", 1: "#2f6db3"}  # the same in darker shades, for white text on them
CENTRE_CHIP = "#7a4fc0"
TASKS = ["Single point", "Optimize geometry"]
# On your own computer, calculations belong to a project on disk and run through a queue of
# background processes (local_mode.py); the hosted app keeps one session's results in memory.
LOCAL = not deployment.hosted()
DEFAULT_XC, DEFAULT_BASIS = deployment.DEFAULT_METHOD[deployment.mode()]
DEFAULTS = {
    "ds_molecule": "Water", "ds_xyz_custom": "", "ds_xc": DEFAULT_XC, "ds_basis": DEFAULT_BASIS, "ds_ao": "SAO",
    "ds_aux": default_auxbasis(DEFAULT_XC), "ds_df": True, "ds_grid": 3, "ds_guess": "sano", "ds_conv": 1e-6, "ds_maxit": 20,
    "ds_level_shift": 0.0, "ds_damping": 0.0,
    "ds_charge_methods": list(analysis.CHARGE_METHODS), "ds_charge_view": "mulliken", "ds_loc_scheme": "pipek_mezey", "ds_loc_cores": False,
    "ds_also": [], "ds_res": 40, "ds_arrow_scale": 1.0, "ds_unit": "Ha", "ds_orbital": None,
    "ds_task": TASKS[0], "ds_optimizer": "LBFGS", "ds_fmax": 0.02, "ds_max_cycles": MAX_OPTIMIZATION_CYCLES if deployment.hosted() else deployment.LOCAL_OPTIMIZATION_CYCLES,
    "ds_d3": False, "ds_d3_damping": "d3bj", "ds_d3_atm": False, "ds_gpu": False,
    "ds_pubchem_query": "", "ds_pubchem_kind": "Name or CID",
}
# The local defaults up to version 0.1.0, which projects from that time do not name (see below).
FORMER_METHOD = {"ds_xc": "LDA", "ds_basis": "sto-3g", "ds_aux": "def2-universal-jfit"}

st.markdown(
    """
    <style>
      .block-container { padding-top: 2.4rem; }
      div[data-testid="stMetric"] { background: rgba(128, 128, 128, 0.07); border: 1px solid rgba(128, 128, 128, 0.2);
                                    border-radius: 10px; padding: 8px 12px; }
      div[data-testid="stMetricValue"] { font-size: 1.35rem; }
      /* Keep the 3D view in sight while scrolling through the settings and results on wide screens. */
      @media (min-width: 1000px) {
        div[data-testid="stColumn"]:has(#ds-viewer-column) { position: sticky; top: 3.75rem; align-self: flex-start; }
      }
      @media (max-width: 640px) {
        div[data-testid="stColumn"]:has(#ds-viewer-column) iframe { height: 420px !important; }
        /* Metric cards two per row instead of one per row. */
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[data-testid="stMetric"]) { flex-direction: row; flex-wrap: wrap; gap: 0.6rem; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[data-testid="stMetric"]) > div[data-testid="stColumn"] {
          min-width: calc(50% - 0.6rem) !important; width: calc(50% - 0.6rem) !important; flex: 1 1 calc(50% - 0.6rem) !important; }
        div[data-testid="stMetricValue"] { font-size: 1.1rem; }
        /* Keep the molecule picker and its icon buttons on one line. */
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:first-child #ds-mol-row) { flex-direction: row !important; flex-wrap: nowrap !important; gap: 0.4rem; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:first-child #ds-mol-row) > div[data-testid="stColumn"] { width: auto !important; min-width: 0 !important; flex: 0 0 3rem !important; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:first-child #ds-mol-row) > div[data-testid="stColumn"]:first-child { flex: 1 1 0% !important; }
      }
      /* Tablets in portrait and phones: view on top, setup and results below, each full width. */
      @media (max-width: 999px) {
        div[data-testid="stHorizontalBlock"]:has(#ds-viewer-column) { flex-direction: column; }
        div[data-testid="stHorizontalBlock"]:has(#ds-viewer-column) > div[data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- remembered settings
# Streamlit forgets a widget's value when another page is shown, so each setting is kept in
# a second session-state entry and copied back into the widget on every run.
def _keep(key, default):
    store = "_keep_" + key
    st.session_state[key] = st.session_state.get(store, default)


def _store(key):
    st.session_state["_keep_" + key] = st.session_state[key]


def _set(key, value):
    st.session_state[key] = value
    st.session_state["_keep_" + key] = value


def functional_changed():
    """The auxiliary basis follows the functional (exact exchange needs the larger set) unless it is one the user typed."""
    _store("ds_xc")
    if st.session_state.get("_keep_ds_aux", DEFAULTS["ds_aux"]).strip().lower() in DEFAULT_AUXBASIS_SETS:
        _set("ds_aux", default_auxbasis(st.session_state.ds_xc))


def spin_key(field, molecule):
    """Where a molecule's "charge", "spin" menu entry or starting "moments" is kept: every molecule has its own."""
    return f"ds_{field}_{'custom' if molecule == 'Custom' else molecule}"


def spin_fields():
    """The charge, spin menu entry and starting moments of the molecule on the page, as open_shell.fields() gives them."""
    return {field: st.session_state[spin_key(field, st.session_state.ds_molecule)] for field in ("charge", "spin", "moments")}


def set_custom_structure(xyz_text, notice=None, spin=None):
    """Make xyz_text the current molecule (the examples themselves stay as they are).

    spin: its charge and spin state (the dict of open_shell.fields()); without them it is neutral
    and its spin state automatic."""
    _set("ds_xyz_custom", xyz_text)
    _set("ds_molecule", "Custom")
    for field, value in {"charge": 0, "spin": "auto", "moments": "", **(spin or {})}.items():
        _set(spin_key(field, "Custom"), value)
    if notice:
        st.session_state.ds_notice = notice


if LOCAL:
    project = local_mode.project()
    if st.session_state.pop("lm_fresh_open", False):  # just opened: its saved settings and structure
        local_mode.apply_page_state(project.state())
        # A project saves only the settings that were changed, plus its method from here on: one that has runs but names
        # no method used the former defaults, and keeps them so that it still opens with its results.
        _method = FORMER_METHOD if project.runs() else DEFAULTS
        for _key in FORMER_METHOD:
            if "_keep_" + _key not in st.session_state:
                st.session_state["_keep_" + _key] = _method[_key]
    _applied = st.session_state.pop("lm_apply_structure", None)  # an optimization of this session finished
    if _applied:
        set_custom_structure(_applied["xyz"], _applied["notice"], open_shell.fields(_applied["settings"]))
for _key, _default in DEFAULTS.items():
    _keep(_key, _default)
if st.session_state.ds_molecule not in EXAMPLE_MOLECULE_CHOICES:
    st.session_state.ds_molecule = DEFAULTS["ds_molecule"]
if st.session_state.ds_task not in TASKS:
    st.session_state.ds_task = TASKS[0]
XYZ_KEY = "ds_xyz_custom" if st.session_state.ds_molecule == "Custom" else f"ds_xyz_{st.session_state.ds_molecule}"
if XYZ_KEY != "ds_xyz_custom":
    _keep(XYZ_KEY, {**EXAMPLE_MOLECULES, **OPEN_SHELL_MOLECULES}[st.session_state.ds_molecule])
CHARGE_KEY, SPIN_KEY, MOMENTS_KEY = (spin_key(field, st.session_state.ds_molecule) for field in ("charge", "spin", "moments"))
for _key, _field, _default in ((CHARGE_KEY, "charge", 0), (SPIN_KEY, "spin", "auto"), (MOMENTS_KEY, "moments", "")):
    _keep(_key, EXAMPLE_SPIN_STATES.get(st.session_state.ds_molecule, {}).get(_field, _default))


# ---------------------------------------------------------------- helpers
def parse_atoms(xyz_text):
    if not xyz_text.strip():
        return None, "Paste, upload or import coordinates to begin."
    try:
        return ase_read(StringIO(xyz_text.strip() + "\n"), format="xyz"), None
    except Exception as exc:
        return None, f"Could not read the XYZ coordinates: {exc}"


def orbital_name(orbital, labels):
    """An orbital, or what else a surface shows, with its label (open_shell.tags): "α MO 4 · HOMO"."""
    return " · ".join(part for part in (open_shell.subject_name(orbital), labels.get(orbital)) if part)


def surface_name(key, labels):
    orbital, resolution = key
    return f"{orbital_name(orbital, labels)} · {resolution}³"


def forces_supported(dft):
    # PyFock's analytical gradient (DFT_Grad) covers every functional offered here, with or without
    # density fitting. It only needs a converged SCF.
    return bool(dft.converged)


def use_optimization_forces(result, opt):
    """Give the SCF at an optimized structure the forces that the optimization's last step calculated there."""
    if result["forces"] is None and forces_supported(result["dft"]):
        forces = final_forces(opt, result["energy"], open_shell.found_multiplicity(result["dft"]), result["settings"]["conv_crit"])
        if forces is not None:
            result["forces"], result["forces_source"] = forces, "optimization"


def forces_table(forces, symbols):
    forces = np.asarray(forces)
    table = pd.DataFrame(forces, columns=["Fx (Ha/Bohr)", "Fy (Ha/Bohr)", "Fz (Ha/Bohr)"])
    table.insert(0, "Atom", [f"{symbol}{i + 1}" for i, symbol in enumerate(symbols)])
    table["|F| (Ha/Bohr)"] = np.linalg.norm(forces, axis=1)
    return table


def optimization_script(opt, use_gpu):
    o = opt["settings"]
    return build_reproduction_script(
        xyz_content=opt["start_xyz"], optimizer_name=o["optimizer"], force_convergence=o["fmax"],
        functional=o["xc_functional"], basis_set=o["basis_set"], auxiliary_basis=o["auxbasis"].strip() or "def2-universal-jfit",
        scf_convergence=o["conv_crit"], scf_max_iterations=o["max_iterations"], use_sao_basis=o["use_sao_basis"],
        grid_level=o["grid_level"], initial_guess=o["initial_guess"], ncores=o["ncores"], max_cycles=o["max_cycles"],
        dispersion=o["dispersion"], use_gpu=use_gpu, density_fitting=density_fitting(o),
        spin=open_shell.with_multiplicity(o, opt.get("multiplicity")),
    )


def spin_metrics(columns, dft, settings):
    """Multiplicity, <S^2> and the electrons of both spins of a spin-polarized result, one per column."""
    found = open_shell.found_multiplicity(dft)
    given = open_shell.spin_settings(settings)["multiplicity"] is not None
    columns[0].metric("Multiplicity", f"{found} ({open_shell.name(found)})" if found in open_shell.NAMES else str(found),
                      help="2S+1, as chosen." if given else "2S+1, found by the SCF.")
    columns[1].metric("⟨S²⟩", f"{dft.S2:.4f}", help=f"A pure {open_shell.name(found)} has S(S+1) = {open_shell.ideal_spin_square(found):g}. "
                                                    "A larger value means that states of higher spin are mixed in (spin contamination).")
    columns[2].metric("α / β", f"{dft.nalpha} / {dft.nbeta}", help=f"The numbers of α and β electrons: {abs(dft.nalpha - dft.nbeta)} unpaired.")


def results_summary(result, homo, lumo):
    dft = result["dft"]
    spin = open_shell.record(dft)  # the orbitals of both spins, <S^2> and the populations; None for a closed shell
    return {
        "settings": result["settings"],
        "pyfock_version": __import__("pyfock").__version__,
        "converged": bool(dft.converged), "iterations": int(dft.niter), "wall_time_s": float(result["elapsed"]),
        "ran_on": device_text(result.get("ran_on_gpu")),
        "total_energy_Ha": float(result["energy"]),
        "dispersion_energy_Ha": float(result.get("dispersion_energy", 0.0)),
        "energy_components_Ha": {
            "kinetic": dft.Kinetic_energy, "nuclear_electron": dft.Nuc_energy, "coulomb": dft.J_energy,
            "exchange_correlation": dft.XC_energy, "nuclear_repulsion": dft.Nuclear_repulsion_energy,
            "exact_exchange": getattr(dft, "Exx_energy", 0.0), "ecp": getattr(dft, "ECP_energy", 0.0),
            "nonlocal_correlation": getattr(dft, "NLC_energy", None) or 0.0,
        },
        "homo_index": homo, "lumo_index": lumo,
        "mo_energies_Ha": None if spin else np.asarray(dft.mo_energies).tolist(),
        "mo_occupations": None if spin else np.asarray(dft.mo_occupations).tolist(),
        "spin": spin,
        "scf_energies_Ha": np.asarray(dft.scf_energies, dtype=float).tolist(),
        "forces_Ha_per_Bohr": None if result["forces"] is None else np.asarray(result["forces"]).tolist(),
        "dipole_Debye": None if result["dipole"] is None else (np.asarray(result["dipole"]) * AU_TO_DEBYE).tolist(),
        "atomic_charges": result.get("charges") or {},
        "localized_orbitals": analysis.record(result.get("localized")),
    }


def results_json(result, homo, lumo):
    return json.dumps(results_summary(result, homo, lumo), indent=2, default=lambda v: None if v is None else float(v))


def calculation_archive(result, opt, homo, lumo, python_script, use_gpu):
    """Every file this calculation produced, as (folder name, zip bytes, file names).

    The optimization is included when the SCF ran on its optimized structure. The zip is built once
    per set of contents and kept with the result, so reruns of the page do not compress it again.
    """
    import hashlib
    import re
    import zipfile
    from datetime import datetime, timezone

    settings = result["settings"]
    with_opt = opt is not None and opt["final_xyz"] == settings["xyz_content"]
    signature = hashlib.sha1(repr((python_script, sorted(result["cubes"], key=str), result["forces"] is None,
                                   result["dipole"] is None,
                                   analysis.computed(result.get("charges")), list(result.get("localized") or {}),
                                   with_opt and (opt["start_xyz"], opt["elapsed"]), use_gpu)).encode()).hexdigest()
    cached = result.get("archive")
    if cached and cached[0] == signature:
        return cached[1:]

    atoms, _ = parse_atoms(settings["xyz_content"])
    formula = atoms.get_chemical_formula() if atoms is not None else "molecule"
    method = f"{settings['xc_functional']}{'-D3' if settings.get('dispersion') else ''}"
    folder = re.sub(r"[^A-Za-z0-9_.+-]+", "-", f"pyfock_{formula}_{method}_{settings['basis_set']}")
    dft = result["dft"]
    files = {
        "input.py": (python_script, "PyFock script that repeats this calculation and every property computed: python input.py"),
        "output.txt": (strip_ansi(result["log"]), "PyFock's output log"),
        "structure.xyz": (settings["xyz_content"].strip() + "\n", "the structure the SCF ran on (Å)"),
        "results.json": (results_json(result, homo, lumo), "settings, energies, orbital energies and every property computed, as JSON"),
        "orbital_energies.csv": (open_shell.orbital_table(dft).to_csv(index=False), "orbital energies (Ha, eV) and occupations"),
    }
    if result.get("dmat_spins"):
        for spin, dmat in zip(open_shell.SYMBOLS, result["dmat_spins"]):
            files[f"density_matrix_{spin}.csv"] = (pd.DataFrame(dmat).to_csv(index=False),
                                                   f"converged density matrix of the {spin} electrons in the AO basis")
    else:
        files["density_matrix.csv"] = (pd.DataFrame(result["dmat"]).to_csv(index=False), "converged density matrix in the AO basis")
    if open_shell.is_polarized(dft) and atoms is not None:
        files["atomic_populations.csv"] = (open_shell.population_table(dft, atoms.get_chemical_symbols()).to_csv(index=False),
                                           "Mulliken charge and spin population of each atom")
    if result["forces"] is not None and atoms is not None:
        files["forces.csv"] = (forces_table(result["forces"], atoms.get_chemical_symbols()).to_csv(index=False),
                               "analytical forces on each atom (Ha/Bohr)")
    if result.get("charges") and atoms is not None:
        files["atomic_charges.csv"] = (analysis.charges_table(result["charges"], atoms.get_chemical_symbols()).to_csv(index=False),
                                       f"charge of each atom: {', '.join(analysis.CHARGE_METHODS[m] for m in analysis.computed(result['charges']))}")
    for key, entry in (result.get("localized") or {}).items():
        stem = f"localized_orbitals/{analysis.file_stem(key)}"
        files[f"{stem}.csv"] = (analysis.orbitals_table(entry, atoms.get_chemical_symbols()).to_csv(index=False),
                                f"{analysis.key_name(key)} orbitals: what each one is, its atoms, centre and spread")
        for spin, coefficients in entry["coefficients"].items():
            files[f"{stem}_coefficients{'' if spin is None else '_' + spin}.csv"] = (
                pd.DataFrame(coefficients, columns=range(1, coefficients.shape[1] + 1)).to_csv(index=False),
                f"their coefficients{'' if spin is None else f' ({spin} electrons)'}: one column per orbital, one row per basis function")
    for key in result["cubes"]:
        files[f"cubes/{open_shell.cube_filename(*key)}"] = (result["cubes"][key], "Gaussian cube file")
    if with_opt:
        files.update({
            "optimization/start_structure.xyz": (opt["start_xyz"].strip() + "\n", "structure the optimization started from"),
            "optimization/optimized_structure.xyz": (opt["final_xyz"], "optimized structure (the same as structure.xyz)"),
            "optimization/optimized_structure.extxyz": (opt["optimized_extxyz"], "optimized structure with its energy and forces"),
            "optimization/trajectory.extxyz": (opt["trajectory_extxyz"], "every optimization frame with its energy and forces"),
            "optimization/optimize.py": (optimization_script(opt, use_gpu), "PyFock + ASE script that repeats the optimization"),
            "optimization/optimizer_log.txt": (opt["optimizer_log"] or "No optimizer log was produced.\n", "ASE optimizer log"),
            "optimization/output.txt": (strip_ansi(opt.get("pyfock_log", "")) or "No PyFock output was captured.\n",
                                        "PyFock output during the optimization"),
        })
    cube_count = len(result["cubes"])
    state = open_shell.describe(settings, open_shell.found_multiplicity(dft))
    lines = [
        f"PyFock calculation: {formula} · {method}/{settings['basis_set']}{f' · {state}' if state else ''}",
        f"Total energy {float(result['energy']):.10f} Ha · {'converged' if dft.converged else 'NOT converged'} in "
        f"{int(dft.niter)} iterations · {float(result['elapsed']):.2f} s on the {device_text(result.get('ran_on_gpu'))}",
        f"PyFock {__import__('pyfock').__version__} · PyFock GUI · {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
        "",
    ]
    width = max(len(name) for name in files) + 2
    for name, (_, about) in files.items():
        if name.startswith("cubes/"):
            continue
        lines.append(f"{name.ljust(width)}{about}")
    if cube_count:
        lines.append(f"{'cubes/'.ljust(width)}{cube_count} Gaussian cube file{'s' if cube_count > 1 else ''} (orbitals, density)")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr(f"{folder}/README.txt", "\n".join(lines) + "\n")
        for name, (content, _) in files.items():
            archive.writestr(f"{folder}/{name}", content)
    names = ["README.txt", *files]
    result["archive"] = (signature, folder, buffer.getvalue(), names)
    return folder, buffer.getvalue(), names


def energy_text(value_ha, unit, digits=8):
    return f"{value_ha * HARTREE_IN[unit]:.{digits if unit == 'Ha' else max(digits - 3, 3)}f} {unit}"


def strip_ansi(text):
    import re
    return re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])").sub("", text)


def device_text(ran_on_gpu):
    return f"GPU ({gpu_status()[1]})" if ran_on_gpu else "CPU"


def queue(*tasks):
    st.session_state.setdefault("ds_pending", []).extend(tasks)


def localize_task():
    """Localized orbitals with the scheme chosen in their tab."""
    return {"kind": "localize", "scheme": st.session_state.get("ds_loc_scheme") or DEFAULTS["ds_loc_scheme"],
            "cores": bool(st.session_state.get("ds_loc_cores"))}


def queue_charges():
    queue(*({"kind": "charges", "method": method} for method in st.session_state.get("ds_charge_methods") or []))


def draw_localized(table_key, orbitals):
    """A row of the table of localized orbitals was selected: show that orbital in the 3D view."""
    rows = ((st.session_state.get(table_key) or {}).get("selection") or {}).get("rows") or []
    if rows and rows[0] < len(orbitals):
        queue({"kind": "cube", "orbital": orbitals[rows[0]]})


def queue_run():
    tasks = [{"kind": "optimize"}] if st.session_state.get("ds_task") == TASKS[1] else [{"kind": "run"}]
    also = st.session_state.get("ds_also") or []
    if "Forces" in also:
        tasks.append({"kind": "forces", "auto": True})
    if "Dipole" in also:
        tasks.append({"kind": "dipole"})
    if "HOMO & LUMO" in also:
        tasks.append({"kind": "homo_lumo"})
    if "Density" in also:
        tasks.append({"kind": "cube", "orbital": None})
    if "Spin density" in also:
        tasks.append({"kind": "cube", "orbital": open_shell.SPIN_DENSITY})
    if "Charges" in also:
        tasks += [{"kind": "charges", "method": method} for method in analysis.CHARGE_METHODS]
    if "Bonds & lone pairs" in also:
        tasks.append(localize_task())
    queue(*tasks)


def load_upload():
    upload = st.session_state.get("ds_upload")
    if upload is not None:
        set_custom_structure(upload.getvalue().decode("utf-8", errors="replace"), f"Loaded {upload.name}.")


@st.cache_data(ttl=24 * 3600, max_entries=200, show_spinner=False)
def fetch_from_pubchem(query, smiles):
    import pubchem
    return pubchem.fetch(query, smiles=smiles)


def import_from_pubchem():
    import pubchem
    query = (st.session_state.get("ds_pubchem_query") or "").strip()
    smiles = st.session_state.get("ds_pubchem_kind") == "SMILES"
    if not query:
        st.session_state.ds_pubchem_msg = ("error", "Enter a SMILES string." if smiles else "Enter a compound name or a PubChem CID.", None)
        return
    try:
        record = fetch_from_pubchem(query, smiles)
    except pubchem.PubChemError as exc:
        st.session_state.ds_pubchem_msg = ("error", str(exc), None)
        return
    name = f"{record['title']} ({record['formula'] or str(record['natoms']) + ' atoms'}, CID {record['cid']})"
    if record["dimension"] == "3D":
        message = ("success", f"Imported {name}: PubChem's 3D conformer.")
    else:
        message = ("warning", f"Imported {name}. PubChem has only a 2D drawing of it, so this is a rough 3D "
                              "guess: optimize the geometry before trusting energies.")
    if record["charge"]:
        message = (message[0], message[1] + f" Its net charge, {record['charge']:+d}, is set below.")
    st.session_state.ds_pubchem_msg = message + (record["xyz"],)
    set_custom_structure(record["xyz"], spin={"charge": int(record["charge"])})


def import_on_enter():
    _store("ds_pubchem_query")
    if (st.session_state.get("ds_pubchem_query") or "").strip():
        import_from_pubchem()


def apply_viewer_edit():
    """An atom was deleted or replaced in the 3D view: that structure becomes the molecule."""
    value = st.session_state.get("ds_viewer")
    if not isinstance(value, dict) or value.get("kind") != "edit" or not value.get("xyz"):
        return
    if value.get("id") == st.session_state.get("_ds_edit_applied"):
        return
    st.session_state._ds_edit_applied = value.get("id")
    spin = spin_fields()
    if value["xyz"].split(None, 1)[0] != st.session_state[XYZ_KEY].split(None, 1)[0]:
        spin["moments"] = ""  # they were given per atom, and the atoms are no longer the same
    set_custom_structure(value["xyz"], f"Edited in the 3D view: {value.get('summary', 'structure changed')}.", spin)


def pick_orbital_from_plot():
    def field(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    points = field(field(st.session_state.get("ds_mo_plot") or {}, "selection") or {}, "points") or []
    if points:
        data = field(points[0], "customdata")
        if data is None:
            data = field(points[0], "point_index")
        orbital = data[0] if isinstance(data, (list, tuple)) else data
        if orbital is not None:
            _set("ds_orbital", orbital if isinstance(orbital, str) else int(orbital))


def note_in_history(result, column, value):
    history = st.session_state.get("ds_history", [])
    row = result.get("history_row")
    if row is not None and row < len(history):
        history[row][column] = value


def focus_surface(key, run_id=None):
    if run_id is not None:  # a saved run (local mode)
        local_mode.set_focus(run_id, key)
        return
    result = st.session_state.get("ds_result")
    if result is not None:
        result["focus"] = list(key)


def restore_start_structure():
    opt = st.session_state.get("ds_opt")
    if opt is None:
        return
    choice, spin = opt["start_choice"], open_shell.fields(opt["settings"])
    if choice == "Custom":
        set_custom_structure(opt["start_xyz"], "Restored the starting structure of the optimization.", spin)
    else:
        _set(f"ds_xyz_{choice}", opt["start_xyz"])
        _set("ds_molecule", choice)
        for field, value in spin.items():
            _set(spin_key(field, choice), value)
        st.session_state.ds_notice = "Restored the starting structure of the optimization."


def use_optimized_structure():
    opt = st.session_state.get("ds_opt")
    if opt is not None:
        set_custom_structure(opt["final_xyz"], "The optimized structure is the current molecule again.", open_shell.fields(opt["settings"]))


# ---------------------------------------------------------------- current settings
molecule_xyz = st.session_state[XYZ_KEY]
atoms, atoms_error = parse_atoms(molecule_xyz)
if st.session_state.ds_xc not in XC_FUNCTIONALS:
    st.session_state.ds_xc = DEFAULTS["ds_xc"]
xc_now = st.session_state.ds_xc
# Functionals whose library is missing here are left out, except one a saved run or project uses.
functional_choices = [k for k in XC_FUNCTIONALS if k == xc_now or functional_needs(k) is None]
hidden_functionals = [k for k in XC_FUNCTIONALS if k not in functional_choices]
hidden_text = "" if not hidden_functionals else (
    " Not offered because their library is missing here: "
    + "; ".join(f"{', '.join(k for k in hidden_functionals if functional_needs(k) == need)} (needs {need})"
                for need in dict.fromkeys(functional_needs(k) for k in hidden_functionals)) + ".")
# The charge and the spin state: a menu entry that the number of electrons does not allow falls back to "auto".
charge_now = int(st.session_state[CHARGE_KEY])
numbers = None if atoms is None else atoms.get_atomic_numbers()
spin_choices = ["auto"] if atoms is None else open_shell.choices(numbers, charge_now)
if st.session_state[SPIN_KEY] not in spin_choices:
    st.session_state[SPIN_KEY] = "auto"
multiplicity, spin_polarized = (1, False) if atoms is None else open_shell.resolve(st.session_state[SPIN_KEY], numbers, charge_now)
moments, spin_problem = None, None
if spin_polarized:
    try:
        moments = open_shell.parse_moments(st.session_state[MOMENTS_KEY], len(atoms))
    except ValueError as exc:
        spin_problem = str(exc)
d3_choices = D3_DAMPING.get(xc_now, ())
d3_installed = dftd3_available()
d3_on = bool(st.session_state.ds_d3) and bool(d3_choices) and d3_installed
d3_damping = st.session_state.ds_d3_damping if st.session_state.ds_d3_damping in d3_choices else (d3_choices[0] if d3_choices else "d3bj")
settings = dict(
    xyz_content=molecule_xyz, basis_set=st.session_state.ds_basis, auxbasis=st.session_state.ds_aux,
    density_fitting=bool(st.session_state.ds_df),
    xc_functional=xc_now, grid_level=int(st.session_state.ds_grid),
    initial_guess=st.session_state.ds_guess, conv_crit=float(st.session_state.ds_conv),
    max_iterations=int(st.session_state.ds_maxit), ncores=deployment.cores(), use_sao_basis=st.session_state.ds_ao == "SAO",
    dispersion={"method": d3_method(xc_now), "version": d3_damping, "atm": bool(st.session_state.ds_d3_atm)} if d3_on else None,
    charge=charge_now, multiplicity=multiplicity, spin_polarized=spin_polarized, atomic_moments=moments,
    level_shift=float(st.session_state.ds_level_shift),
    damping=float(st.session_state.ds_damping),
)
if atoms is not None and spin_problem is None:
    try:
        open_shell.check(settings)
    except ValueError as exc:
        spin_problem = str(exc)
gpu_wanted = bool(st.session_state.ds_gpu)
gpu_reason = gpu_status()[1]  # the name of the GPU, where there is one
if LOCAL:
    # A saved run is shown while the page has the structure and settings it was computed with.
    opt_choice = {"optimizer": st.session_state.ds_optimizer, "fmax": float(st.session_state.ds_fmax),
                  "max_cycles": int(st.session_state.ds_max_cycles)}
    fp_scf = projects.fingerprint(settings) if atoms is not None else None
    fp_opt = projects.fingerprint(settings, opt_choice) if atoms is not None else None
    runs = project.runs()
results_cleared = False
if st.session_state.get("ds_result") is not None and st.session_state.ds_result["settings"] != settings:
    if {**st.session_state.ds_result["settings"], "ncores": settings["ncores"]} == settings:
        st.session_state.ds_result["settings"]["ncores"] = settings["ncores"]  # only the core count changed: keep the results
    else:
        st.session_state.pop("ds_result")
    results_cleared = True
if st.session_state.get("ds_error") is not None and st.session_state.ds_error[2] != settings:
    st.session_state.pop("ds_error")


# ---------------------------------------------------------------- work queue
def history_row(task, energy_ha, gap_ev, steps, converged, elapsed, ran_on_gpu, multiplicity):
    history = st.session_state.setdefault("ds_history", [])
    history.append({
        "Run": len(history) + 1,
        "Task": task,
        "Molecule": atoms.get_chemical_formula(),
        "Charge": settings["charge"],
        "Mult.": multiplicity,
        "Functional": settings["xc_functional"],
        "D3": "–" if not settings["dispersion"] else D3_DAMPING_LABELS[settings["dispersion"]["version"]].split(", ")[1],
        "Basis": settings["basis_set"],
        "AO": "SAO" if settings["use_sao_basis"] else "CAO",
        "Grid": "–" if settings["xc_functional"] == "HF" else settings["grid_level"],
        "RI": "on" if settings["density_fitting"] else "off",
        "Energy (Ha)": float(energy_ha),
        "Gap (eV)": gap_ev,
        "Iterations / cycles": int(steps),
        "Converged": bool(converged),
        "Time (s)": round(float(elapsed), 2),
        "Device": "GPU" if ran_on_gpu else "CPU",
        "|μ| (D)": None,
        "max |F| (Ha/Bohr)": None,
        "Analysis": None,
    })
    return len(history) - 1


def run_scf_task(area, turn):
    from calculation_workflow import run_scf
    turn.take()
    log = io.StringIO()
    with area:
        with st.status("Running the SCF calculation…", expanded=False) as status:
            try:
                if atoms is None:
                    raise ValueError(atoms_error)
                with capture_output(log):
                    completed = run_scf(dict(settings, use_gpu=gpu_wanted))
            except Exception as exc:
                st.session_state.ds_error = (str(exc), log.getvalue(), dict(settings))
                st.session_state.pop("ds_result", None)
                status.update(label="The SCF calculation failed", state="error")
                return False
            completed["settings"] = dict(settings)  # the GPU choice only changes scripts, not results
            completed["gpu_requested"] = gpu_wanted
            completed["log"] = log.getvalue()
            completed["focus"] = None
            completed["cube_order"] = []
            dft = completed["dft"]
            completed["history_row"] = history_row("SCF", completed["energy"], open_shell.gap(dft), dft.niter, dft.converged,
                                                   completed["elapsed"], completed["ran_on_gpu"], open_shell.found_multiplicity(dft))
            opt = st.session_state.get("ds_opt")
            if opt is not None and {**opt["settings"], **settings} == {**opt["settings"], "xyz_content": opt["final_xyz"], "ncores": settings["ncores"]}:
                use_optimization_forces(completed, opt)  # the same method at the structure it ended with
                if completed["forces"] is not None:
                    completed["actions"].append({"kind": "forces"})
                    note_in_history(completed, "max |F| (Ha/Bohr)", float(np.linalg.norm(completed["forces"], axis=1).max()))
            st.session_state.ds_result = completed
            st.session_state.pop("ds_error", None)
            verdict = "converged" if dft.converged else "did not converge"
            status.update(label=f"SCF {verdict} in {dft.niter} iterations · {completed['elapsed']:.1f} s · "
                                f"{device_text(completed['ran_on_gpu'])}",
                          state="complete" if dft.converged else "error")
    return True


def optimize_task(area, turn):
    from calculation_workflow import use_gpu_for
    from geometry_optimization import run_optimization, to_hartree
    turn.take()
    opt_settings = dict(settings, optimizer=st.session_state.ds_optimizer, fmax=float(st.session_state.ds_fmax),
                        max_cycles=int(st.session_state.ds_max_cycles))
    on_gpu = use_gpu_for(dict(settings, use_gpu=gpu_wanted))
    log = io.StringIO()
    with area:
        with st.status("Optimizing the geometry…", expanded=True) as status:
            progress = st.progress(0.0, text="Cycle 0: energy and forces of the starting structure…")
            live_table = st.empty()

            def on_step(records):
                last = records[-1]
                cycle = int(last["Cycle"])
                progress.progress(min(cycle / opt_settings["max_cycles"], 1.0),
                                  text=f"Cycle {cycle}/{opt_settings['max_cycles']} · E = {last['Energy (eV)']:.6f} eV · "
                                       f"max |F| = {last['Maximum Force (eV/Å)']:.4f} eV/Å (target {opt_settings['fmax']:.3f})")
                live_table.dataframe(pd.DataFrame(records).style.format({"Energy (eV)": "{:.6f}", "Maximum Force (eV/Å)": "{:.5f}"}),
                                     hide_index=True, use_container_width=True, height=min(38 + 35 * len(records), 240))

            try:
                if atoms is None:
                    raise ValueError(atoms_error)
                with capture_output(log):
                    outcome = run_optimization(dict(opt_settings, use_gpu=on_gpu), on_step=on_step)
            except Exception as exc:
                st.session_state.ds_error = (f"Geometry optimization failed: {exc}", log.getvalue(), dict(settings))
                status.update(label="The geometry optimization failed", state="error")
                return False
            records = outcome["records"]
            cycles = int(records[-1]["Cycle"])
            comment = (f"{atoms.get_chemical_formula()} optimized with PyFock {settings['xc_functional']}/{settings['basis_set']}"
                       f"{' + D3' if settings['dispersion'] else ''} ({opt_settings['optimizer']}, {cycles} cycles, "
                       f"{'converged' if outcome['converged'] else 'not converged'})")
            lines = outcome["optimized_xyz"].splitlines()
            final_xyz = "\n".join([lines[0], comment] + lines[2:]) + "\n"
            pyfock_log = log.getvalue()
            if len(pyfock_log) > 150_000:
                pyfock_log = "[Earlier output omitted]\n" + pyfock_log[-150_000:]
            outcome.update(settings=opt_settings, start_xyz=molecule_xyz, start_choice=st.session_state.ds_molecule,
                           final_xyz=final_xyz, pyfock_log=pyfock_log, ran_on_gpu=on_gpu, gpu_requested=gpu_wanted)
            st.session_state.ds_opt = outcome
            history_row("Optimization", to_hartree(records[-1]["Energy (eV)"]), None, cycles, outcome["converged"],
                        outcome["elapsed"], on_gpu, outcome.get("multiplicity", settings["multiplicity"]))
            verdict = "converged" if outcome["converged"] else "stopped before converging"
            status.update(label=f"Geometry optimization {verdict} after {cycles} cycles · {outcome['elapsed']:.1f} s",
                          state="complete" if outcome["converged"] else "error")
            set_custom_structure(final_xyz, f"Geometry optimization {verdict} after {cycles} cycles; the optimized "
                                            "structure is now the molecule. Step through the path with the buttons on the view.",
                                 open_shell.fields(settings))
    return True


def property_task(task, area, turn):
    from calculation_workflow import calculate_dipole, calculate_forces, generate_cube
    result = st.session_state.get("ds_result")
    if result is None:
        return
    dft, kind = result["dft"], task["kind"]
    homo, lumo = open_shell.frontier(dft)
    if kind == "homo_lumo":
        if homo is None:
            area.info("This system has no HOMO/LUMO pair to plot.")
            return
        for orbital in (homo, lumo):
            property_task({"kind": "cube", "orbital": orbital}, area, turn)
        return
    if kind == "localize":
        task = dict(task, scheme=analysis.scheme_for(task["scheme"], len(atoms)))
    if kind == "forces" and not forces_supported(dft):
        area.info("Forces were skipped: they need a converged SCF.")
        return
    if kind == "cube" and task["orbital"] == open_shell.SPIN_DENSITY and not open_shell.is_polarized(dft):
        return  # a closed shell has none
    if kind == "cube":
        resolution = int(st.session_state.ds_res)
        key = (task["orbital"], resolution)
        if key in result["cubes"]:
            result["cube_order"] = [k for k in result["cube_order"] if k != key] + [key]
            result["focus"] = list(key)
            return
        label = open_shell.generating(task["orbital"])
        action = {"kind": "cube", "orbital": task["orbital"], "resolution": resolution}
        compute = lambda: generate_cube(result, task["orbital"], resolution)  # noqa: E731

        def save(value):
            result["cubes"][key] = value
            result["cube_order"] = [k for k in result["cube_order"] if k != key] + [key]
            result["focus"] = list(key)
    elif kind == "forces":
        if result["forces"] is not None:
            return
        label, action = "Calculating forces", {"kind": "forces"}
        compute = lambda: calculate_forces(result)  # noqa: E731

        def save(value):
            result["forces"] = value
            note_in_history(result, "max |F| (Ha/Bohr)", float(np.linalg.norm(value, axis=1).max()))
    elif kind == "dipole":
        if result["dipole"] is not None:
            return
        label, action = "Calculating the dipole moment", {"kind": "dipole"}
        compute = lambda: calculate_dipole(result)  # noqa: E731

        def save(value):
            result["dipole"] = value
            note_in_history(result, "|μ| (D)", float(np.linalg.norm(value) * AU_TO_DEBYE))
    elif kind == "charges":
        method = task["method"]
        if method in result["charges"]:
            return
        label, action = analysis.calculating(task), {"kind": "charges", "method": method}
        compute = lambda: analysis.calculate_charges(result, method)  # noqa: E731

        def save(value):
            result["charges"][method] = value
            note_in_history(result, "Analysis", analysis.summary(result["charges"], result["localized"]))
    elif kind == "localize":
        name = analysis.scheme_key(task["scheme"], task["cores"])
        if name in result["localized"]:
            return
        label, action = analysis.calculating(task), {}
        compute = lambda: analysis.localize(result, task["scheme"], task["cores"])  # noqa: E731

        def save(value):
            result["localized"][name] = value
            action.update(analysis.localize_action(value))
            note_in_history(result, "Analysis", analysis.summary(result["charges"], result["localized"]))
    else:
        return
    turn.take()  # only here: what was computed before is shown without waiting
    log = io.StringIO()
    with area:
        with st.spinner(label + "…"):
            try:
                with capture_output(log):
                    value = compute()
                save(value)
                if action not in result["actions"]:
                    result["actions"].append(action)
            except Exception as exc:
                st.error(f"{label} failed: {exc}")
            finally:
                result["log"] += f"\n--- {label} ---\n" + log.getvalue()


def local_submit(pending):
    """Local mode: turn the page's requests into calculations in the project's queue."""
    global runs
    main = next((task for task in pending if task["kind"] in ("run", "optimize")), None)
    tasks = []
    for task in pending:
        if task["kind"] in ("run", "optimize"):
            continue
        task = {k: v for k, v in task.items() if k != "auto"}
        if task["kind"] in ("cube", "homo_lumo"):
            task["resolution"] = int(st.session_state.ds_res)
        if task["kind"] == "localize" and atoms is not None:
            task["scheme"] = analysis.scheme_for(task["scheme"], len(atoms))
        tasks.append(task)
    if main is not None:
        if atoms is None:
            return
        kind = "optimize" if main["kind"] == "optimize" else "scf"
        same = [] if main.get("force") else local_mode.duplicates(runs, kind, fp_scf, fp_opt)
        if same:  # done (or under way) before: remind, and let the user decide
            st.session_state.ds_duplicate = {"kind": kind, "runs": [r["number"] for r in same], "tasks": tasks,
                                             "fingerprint": fp_opt if kind == "optimize" else fp_scf}
            return
        record = local_mode.start_run(project, kind, settings, tasks, gpu_wanted,
                                      optimizer=opt_choice if kind == "optimize" else None,
                                      start_choice=st.session_state.ds_molecule)
        st.session_state.pop("lm_selected", None)
        st.session_state.pop("ds_duplicate", None)
        st.session_state.ds_notice = f"Run {record['number']} {local_mode.queue_text(record['path'], record['job'])}."
    elif tasks:
        target, _, _ = local_mode.pick_runs(runs, fp_scf, fp_opt, st.session_state.get("lm_selected"))
        record = local_mode.saved_record(target)
        if record is None:
            st.session_state.ds_notice = "Run the SCF first: properties are computed from a finished run."
            return
        surfaces = [(t.get("orbital"), t["resolution"]) for t in tasks if t["kind"] == "cube"]
        if any(t["kind"] == "homo_lumo" for t in tasks) and record.get("lumo_index") is not None:
            surfaces.append((record["lumo_index"], int(st.session_state.ds_res)))
        if surfaces:
            local_mode.set_focus(target["id"], surfaces[-1])
        missing = local_mode.missing_tasks(record, tasks)
        if missing:
            job_id = local_mode.add_properties(project, target, missing, gpu_wanted, deployment.cores())
            st.session_state.ds_notice = f"Run {target['number']}: {', '.join(local_mode._task_names(missing))} " \
                                         f"{local_mode.queue_text(target['path'], job_id)}."
    runs = project.runs()


def show_duplicate_run(number):
    run = next((r for r in project.runs() if r["number"] == number), None)
    if run is not None:
        local_mode.load_run(run)
    st.session_state.pop("ds_duplicate", None)


def add_to_duplicate_run(number, tasks):
    st.session_state.lm_selected = number
    st.session_state.ds_pending = [dict(t) for t in tasks]
    st.session_state.pop("ds_duplicate", None)


def run_again(kind, tasks):
    st.session_state.ds_pending = [{"kind": "optimize" if kind == "optimize" else "run", "force": True}] + [dict(t) for t in tasks]
    st.session_state.pop("ds_duplicate", None)


def render_duplicate(duplicate):
    """The reminder that this exact calculation was done (or is under way) before, and the choices."""
    by_number = {r["number"]: r for r in runs}
    same = [by_number[n] for n in duplicate["runs"] if n in by_number]
    if not same:
        st.session_state.pop("ds_duplicate", None)
        return
    latest = same[-1]
    number, state = latest["number"], latest.get("state")
    what = "geometry optimization" if duplicate["kind"] == "optimize" else "calculation"
    if state in local_mode.ACTIVE:
        text = f"This exact {what} is already {'running' if state == 'running' else 'waiting in the queue'} as **Run {number}**."
    else:
        info = latest.get("summary") or {}
        details = [(latest.get("created") or "")[:16].replace("T", " ")]
        if info.get("energy_Ha") is not None:
            details.append(f"E = {info['energy_Ha']:.8f} Ha")
        version = latest.get("pyfock_version")
        if version:
            details.append(f"PyFock {version}")
        text = (f"This exact {what} was already done as **Run {number}** ({' · '.join(d for d in details if d)}). "
                "Its results are saved in this project.")
        installed = __import__("pyfock").__version__
        if version and version != installed:
            text += f" It was computed with PyFock {version}; this computer has PyFock {installed}."
    if len(same) > 1:
        text += f" (Runs {', '.join(str(r['number']) for r in same)} all have these settings.)"
    st.warning(text, icon=":material/content_copy:")
    record = local_mode.saved_record(latest) if state == "done" else None
    missing = local_mode.missing_tasks(record, duplicate["tasks"]) if record is not None and duplicate["tasks"] else []
    if state == "done":
        st.button(f"Show run {number}", icon=":material/visibility:", use_container_width=True, type="primary",
                  on_click=show_duplicate_run, args=(number,), help=f"Make Run {number}'s structure and settings the page's.")
    if missing:
        st.button(f"Add {', '.join(local_mode._task_names(missing))} to run {number}", icon=":material/add:",
                  use_container_width=True, on_click=add_to_duplicate_run, args=(number, missing),
                  help=f"Compute only what Run {number} does not have yet, in Run {number}.")
    choices = st.columns(2)
    choices[0].button("Run again", icon=":material/replay:", use_container_width=True, on_click=run_again,
                      args=(duplicate["kind"], duplicate["tasks"]),
                      help="Compute it once more as a new run; the earlier run stays as it is.")
    choices[1].button("Cancel", icon=":material/close:", use_container_width=True,
                      on_click=lambda: st.session_state.pop("ds_duplicate", None))


def load_selected_run():
    selection = (st.session_state.get("lm_runs_table") or {}).get("selection") or {}
    rows = selection.get("rows") or []
    order = st.session_state.get("lm_runs_order") or []
    if rows and rows[0] < len(order):
        run = projects.read_run(order[rows[0]])
        if run:
            local_mode.load_run(run)


def open_history_spreadsheet(frame):
    path = project.path / "history.csv"
    try:
        projects.write_text(path, frame.to_csv(index=False))
        local_mode.open_file(path)
    except Exception as exc:
        st.session_state.lm_file_message = str(exc)


# ---------------------------------------------------------------- page
if LOCAL and st.session_state.get("ds_pending"):
    local_submit(st.session_state.pop("ds_pending"))  # before anything is drawn, so the page shows the new run
title_col, guide_col = st.columns([3, 1], vertical_alignment="bottom")
with title_col:
    page_title("DFT using PyFock")
    st.caption("Build or import a molecule, run Kohn–Sham DFT or a geometry optimization with PyFock, and explore "
               "every result next to one interactive 3D view.")
with guide_col:
    with st.popover("Guide", icon=":material/school:", use_container_width=True):
        st.markdown(
            "**1 · Molecule** — pick an example, edit the coordinates, upload an `.xyz` file or import from PubChem. "
            "Set its charge and, for a radical, a triplet or another open shell, its spin state. "
            "In the 3D view, click atoms to measure distances, angles and dihedrals; delete or replace selected atoms.  \n"
            "**2 · Method** — choose a functional and a basis set; add D3 dispersion; ⚙ holds the finer settings.  \n"
            "**3 · Run** — a single point, or a geometry optimization; optionally tick properties to compute in the same run.  \n"
            "**4 · Explore** — results are in the tabs; forces, the dipole, orbitals, the spin density and the optimization path appear "
            "in the 3D view, whose buttons switch layers, surfaces, styles and frames.  \n"
            "**5 · Analyse** — **Charges** shows how the electrons are shared among the atoms, **Bonds & lone pairs** turns the orbitals "
            "into chemical bonds. Both use the finished run and take seconds.  \n\n"
            "Hover over any ⓘ for an explanation, and open **Learn** for the theory behind each step. "
            f"More: [PyFock documentation]({DOCS_URL}) · [PyFock website]({WEBSITE_URL})"
            + ("\n\n**Projects** — every calculation is saved in the open project, one numbered run folder each, and "
               "runs in the background (the sidebar shows the queue). Results come back whenever the page has a run's "
               "structure and settings; **History** lists all runs, **Data** their files." if LOCAL else "")
        )
if LOCAL:
    local_mode.project_bar(project, runs)

view_col, work_col = st.columns([1.05, 1], gap="large")
with view_col:
    st.markdown('<span id="ds-viewer-column"></span>', unsafe_allow_html=True)
    status_area = st.container()

pending = st.session_state.pop("ds_pending", [])
if pending and not LOCAL:
    with calculation_turn(status_area, first=pending[0].get("continued", False)) as turn:
        for position, task in enumerate(pending):
            if task["kind"] == "optimize":
                if not optimize_task(status_area, turn):
                    break
                # The optimized structure is now the molecule: compute the energy and the requested
                # properties there, in a fresh run that sees the new structure.
                st.session_state.ds_pending = [{"kind": "run", "continued": True}] + pending[position + 1:]
                st.rerun()
            elif task["kind"] == "run":
                if not run_scf_task(status_area, turn):
                    break
            else:
                property_task(task, status_area, turn)

if LOCAL:
    shown_run, active_runs, failed_run = local_mode.pick_runs(runs, fp_scf, fp_opt, st.session_state.get("lm_selected"))
    result = local_mode.saved_result(shown_run) if shown_run else None
    if result is not None and (result["path"] / "optimization" / "optimization.json").is_file():
        st.session_state.lm_opt_run = str(result["path"])
    opt = local_mode.saved_optimization(st.session_state.get("lm_opt_run"))
    st.session_state.ds_opt = opt  # for the Restore / Use optimized structure buttons
    if result is not None and opt is not None and opt["run_path"] == str(result["path"]):
        use_optimization_forces(result, opt)  # runs of before did not save them as the run's forces
else:
    result = st.session_state.get("ds_result")
    opt = st.session_state.get("ds_opt")
dft = result["dft"] if result else None
homo, lumo = open_shell.frontier(dft) if dft is not None else (None, None)
orbital_labels = {**open_shell.tags(dft), **analysis.labels(result.get("localized"))} if dft is not None else {}
polarized = dft is not None and open_shell.is_polarized(dft)
found_multiplicity = open_shell.found_multiplicity(dft) if dft is not None else None
trajectory_shown = opt is not None and atoms is not None and opt["final_xyz"] == molecule_xyz


# ---------------------------------------------------------------- 3D view
def force_arrow_scale(largest, size):
    """Å per eV/Å. The largest force sets the scale, unless it is so small that its arrow should look small too."""
    return 0.65 * size * float(st.session_state.ds_arrow_scale) / max(largest, FULL_FORCE_ARROW)


def force_arrows(positions, forces, scale, prefix="F"):
    arrows, labels = [], []
    for index, (position, force) in enumerate(zip(positions, forces)):
        norm = float(np.linalg.norm(force))
        if norm >= MIN_FORCE_ARROW:
            end = position + force * scale
            arrows.append({"start": position, "end": end, "radius": 0.06})
            labels.append({"pos": end + force / norm * 0.35, "text": f"{prefix}{index + 1}", "size": 15})
    return {"arrows": arrows, "labels": labels}


def charge_layer(charges, method):
    """The charge of every atom, written on it."""
    values = charges[method]["charges"]
    return {"id": "charges", "label": "Charges", "visible": len(values) <= LABELLED_ATOMS, "group": "numbers",
            "labels": [{"pos": position, "text": analysis.signed(value), "atom": index, "chip": True, "size": 12,
                        "color": CHARGE_CHIPS[0 if abs(value) < 0.005 else -1 if value < 0 else 1]}
                       for index, (position, value) in enumerate(zip(atoms.positions, values))]}


def viewer_surfaces(result, focus):
    """The surfaces to put into the 3D view: the latest ones that are small enough together, and always the one in focus."""
    order = result["cube_order"]
    kept, points = [], 0
    for key in ([focus] if focus in order else []) + [k for k in reversed(order) if k != focus]:
        points += int(key[1]) ** 3
        if len(kept) >= MAX_VIEWER_SURFACES and points > MAX_VIEWER_POINTS:
            break
        kept.append(key)
    return [key for key in order if key in kept]


# The charges and the localized orbitals that the page shows: the ones chosen in their tabs, if they were computed.
charge_methods = analysis.computed((result or {}).get("charges"))
charge_method = next((m for m in (st.session_state.ds_charge_view, *charge_methods) if m in charge_methods), None)
localization_scheme = analysis.scheme_for(st.session_state.ds_loc_scheme, 0 if atoms is None else len(atoms))
localization_key = analysis.scheme_key(localization_scheme, st.session_state.ds_loc_cores)
localization = ((result or {}).get("localized") or {}).get(localization_key)

with view_col:
    if atoms is None:
        st.info(atoms_error)
    else:
        layers, surfaces, active, frames = [], [], -1, None
        size = max(float(np.ptp(atoms.positions, axis=0).max()), 1.0)
        scf_forces = None if result is None or result["forces"] is None else np.asarray(result["forces"]) * HA_PER_BOHR_TO_EV_PER_ANG
        if trajectory_shown:
            path = opt["frames"]
            energies = [frame["energy_ev"] for frame in path]
            frames = []
            for k, frame in enumerate(path):
                fmax = float(np.linalg.norm(frame["forces_ev"], axis=1).max())
                tag = "Start" if k == 0 else ("Optimized" if k == len(path) - 1 and opt["converged"] else f"Cycle {k}")
                frames.append({"positions": frame["positions"],
                               "label": f"{tag} · ΔE {energies[k] - energies[0]:+.4f} eV · max |F| {fmax:.3f} eV/Å"})
            per_frame = [np.asarray(frame["forces_ev"]) for frame in path]
            if scf_forces is not None:
                per_frame[-1] = scf_forces
            largest = max(float(np.linalg.norm(f, axis=1).max()) for f in per_frame)
            scale = force_arrow_scale(largest, size)
            layers.append({"id": "forces", "label": "Forces",
                           "frames": [force_arrows(frame["positions"], f, scale) for frame, f in zip(path, per_frame)]})
        elif scf_forces is not None:
            largest = float(np.linalg.norm(scf_forces, axis=1).max()) if len(scf_forces) else 0.0
            if largest >= MIN_FORCE_ARROW:  # no button for a layer without arrows
                layers.append({"id": "forces", "label": "Forces",
                               **force_arrows(atoms.positions, scf_forces, force_arrow_scale(largest, size))})
        if result is not None and result["dipole"] is not None:
            dipole = np.asarray(result["dipole"]) * AU_TO_DEBYE
            magnitude = float(np.linalg.norm(dipole))
            if magnitude >= MIN_DIPOLE_ARROW:
                center = atoms.positions.mean(axis=0)
                vector = dipole / magnitude * size
                layers.append({"id": "dipole", "label": "Dipole",
                               "arrows": [{"start": center, "end": center + vector, "radius": 0.08, "color": "#f2a541"}],
                               "labels": [{"pos": center + vector * (1 + 0.45 / np.linalg.norm(vector)), "text": "μ", "size": 22, "color": "#f2a541"}]})
        if charge_method is not None:
            layers.append(charge_layer(result["charges"], charge_method))
        if localization is not None:
            layers.append({"id": "centres", "label": "Orbital centres", "group": "numbers",
                           "labels": [{"pos": centre, "text": text, "chip": True, "size": 12, "color": CENTRE_CHIP}
                                      for centre, text in analysis.centre_labels(localization)]})
        if result is not None and result["cube_order"]:
            focus = tuple(result["focus"]) if result.get("focus") else None
            shown = viewer_surfaces(result, focus)
            surfaces = [{"name": surface_name(k, orbital_labels), "cube_text": result["cubes"][k], "signed": k[0] is not None,
                         "isovalue": mol_viewer.SPIN_DENSITY_ISO if k[0] == open_shell.SPIN_DENSITY else None} for k in shown]
            active = shown.index(focus) if focus in shown else -1
        try:
            mol_viewer.scene(
                atoms, height=VIEWER_HEIGHT, key="ds_viewer", on_change=apply_viewer_edit, editable=True,
                layers=layers, surfaces=surfaces, active_surface=active, frames=frames,
                focus=None if result is None else json.dumps(result.get("focus")),
                name=f"{atoms.get_chemical_formula()}-{settings['xc_functional']}-{settings['basis_set']}",
            )
        except Exception as exc:
            st.warning(f"The 3D view could not be drawn: {exc}")
        if result is not None:
            verdict = "converged" if dft.converged else "not converged"
            state_text = open_shell.describe(settings, found_multiplicity)
            st.caption(
                (f"**Run {result['run']['number']}** · " if LOCAL else "") +
                f"**{atoms.get_chemical_formula()}** · {state_text + ' · ' if state_text else ''}{settings['xc_functional']}{'-D3' if settings['dispersion'] else ''}/{settings['basis_set']} · "
                f"E = {result['energy']:.8f} Ha · {verdict} in {dft.niter} iterations · {result['elapsed']:.2f} s on the "
                f"{device_text(result.get('ran_on_gpu'))} · {result['basis'].bfs_nao} basis functions"
            )
        else:
            st.caption(f"**{atoms.get_chemical_formula()}** · {len(atoms)} atoms · {open_shell.electrons(numbers, charge_now)} electrons · "
                       "drag to rotate, click atoms to measure; select atoms to delete or replace them.")
        if trajectory_shown:
            st.caption(f":material/route: The view holds the optimization path ({len(opt['frames'])} frames): "
                       "◀ ▶ step through it, ▶ plays it. Surfaces belong to the optimized structure, the last frame.")
    notice = st.session_state.pop("ds_notice", None)
    if notice:
        st.caption(f":material/info: {notice}")
    if results_cleared and not st.session_state.get("ds_pending") and not notice:
        st.caption(":material/info: Settings changed, so the previous results were cleared. Press **Run** to update them.")
    if LOCAL:
        if local_mode.has_activity(project):
            st.fragment(local_mode.progress_panel, run_every=local_mode.PROGRESS_REFRESH_S)(project)
        for problem in (result or {}).get("errors") or []:
            st.warning(problem["message"], icon=":material/warning:")
        if failed_run is not None and not active_runs:
            what = {"failed": "failed", "interrupted": "was interrupted", "cancelled": "was cancelled"}[failed_run["state"]]
            st.error(f"Run {failed_run['number']} {what}: {failed_run.get('error') or 'no reason was recorded.'}")
            failed_log = Path(failed_run["path"]) / "output.txt"
            if not failed_log.exists():
                failed_log = Path(failed_run["path"]) / "optimization" / "output.txt"
            with st.expander("Output of the failed calculation"):
                st.code(strip_ansi(local_mode.read_text(failed_log, limit=60_000)) or "No output was written.")
        elif result is None and not active_runs and not notice and runs and atoms is not None:
            st.caption(f":material/info: No run in **{project.name}** has this structure and these settings yet. Press **Run**, "
                       "or pick an earlier run under **History**.")
    if st.session_state.get("ds_error") is not None:
        message, error_log, _ = st.session_state.ds_error
        st.error(message if message.startswith("Geometry") else f"Calculation failed: {message}")
        with st.expander("Output of the failed calculation"):
            st.code(strip_ansi(error_log))

# ---------------------------------------------------------------- setup
with work_col:
    with st.container(border=True):
        st.markdown("##### 1 · Molecule")
        pick, edit, upload, search = st.columns([5, 1, 1, 1], vertical_alignment="bottom")
        pick.markdown('<span id="ds-mol-row"></span>', unsafe_allow_html=True)
        pick.selectbox("Molecule", EXAMPLE_MOLECULE_CHOICES, key="ds_molecule", on_change=_store, args=("ds_molecule",),
                       label_visibility="collapsed", help="Example molecules (the last ones are ions, radicals and other open shells); Custom holds your own structure (pasted, uploaded, imported, edited or optimized).")
        with edit.popover("", icon=":material/edit:", help="Edit the XYZ coordinates", use_container_width=True):
            st.text_area("XYZ coordinates", key=XYZ_KEY, height=220, on_change=_store, args=(XYZ_KEY,),
                         placeholder="3\nWater\nO 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0",
                         help="Line 1: number of atoms. Line 2: a title. Then one line per atom: element and x, y, z in Å.")
        with upload.popover("", icon=":material/upload_file:", help="Upload an .xyz file", use_container_width=True):
            st.file_uploader("Upload an .xyz file", type=["xyz"], key="ds_upload", on_change=load_upload)
        with search.popover("", icon=":material/travel_explore:", help="Import a molecule from PubChem", use_container_width=True):
            st.radio("Search by", ["Name or CID", "SMILES"], key="ds_pubchem_kind", on_change=_store, args=("ds_pubchem_kind",),
                     horizontal=True, label_visibility="collapsed")
            st.text_input("Compound", key="ds_pubchem_query", on_change=import_on_enter,
                          placeholder="e.g. caffeine, 2244" if st.session_state.ds_pubchem_kind == "Name or CID" else "e.g. CCO, c1ccccc1",
                          help="PubChem's 3D conformer is used when it has one; otherwise its 2D drawing is lifted to a rough 3D structure.")
            st.button("Import from PubChem", icon=":material/download:", use_container_width=True, on_click=import_from_pubchem)
            st.caption("Needs an internet connection. Data: PubChem (NIH), public domain.")
        pubchem_message = st.session_state.get("ds_pubchem_msg")
        if pubchem_message:
            kind, text, imported_xyz = pubchem_message
            if kind == "error" or imported_xyz == molecule_xyz:  # an import note stays while its structure is shown
                {"success": st.success, "warning": st.warning, "error": st.error}[kind](text, icon=":material/travel_explore:")
            if kind == "error" or imported_xyz != molecule_xyz:
                st.session_state.pop("ds_pubchem_msg")
        if st.session_state.ds_molecule == "Custom" and not molecule_xyz.strip():
            st.caption("Paste coordinates with ✏️, upload a file with ⬆, or import from PubChem with 🔍.")
        elif atoms is not None:
            electron_count = open_shell.electrons(numbers, charge_now)
            unpaired = multiplicity - 1 if multiplicity is not None else 0
            st.caption(f"{atoms.get_chemical_formula()} · {len(atoms)} atoms · elements: {', '.join(sorted(set(atoms.get_chemical_symbols())))}"
                       f" · {electron_count} electrons"
                       + (f" ({(electron_count + unpaired) // 2} α, {(electron_count - unpaired) // 2} β)"
                          if spin_polarized and multiplicity is not None and not spin_problem else ""))
        else:
            st.caption(f":red[{atoms_error}]")
        charge_col, spin_col = st.columns([1, 1.7])
        charge_col.number_input("Charge", min_value=-open_shell.MAX_CHARGE, max_value=open_shell.MAX_CHARGE, step=1, key=CHARGE_KEY,
                                on_change=_store, args=(CHARGE_KEY,),
                                help="Net charge of the molecule in units of e: +1 removes one electron (a cation), −1 adds one (an anion).")
        spin_col.selectbox(
            "Spin state", spin_choices, key=SPIN_KEY, on_change=_store, args=(SPIN_KEY,), disabled=len(spin_choices) == 1,
            format_func=lambda c: "Automatic" if atoms is None else open_shell.choice_label(c, numbers, charge_now),
            help="The multiplicity 2S+1, one more than the number of unpaired electrons. **Automatic**: a singlet for an even number "
                 "of electrons, a doublet for an odd one, and the ground state of a single atom. **Singlet, spin-polarized** lets the "
                 "α and β orbitals of a singlet differ, for stretched bonds and antiferromagnetic coupling (give starting moments). "
                 "**Found by the SCF** leaves the number of unpaired electrons free. Everything but a closed-shell singlet runs with "
                 "separate α and β orbitals (UKS or UHF).")
        if spin_polarized:
            st.text_input(
                "Starting moments (optional)", key=MOMENTS_KEY, on_change=_store, args=(MOMENTS_KEY,),
                placeholder="automatic; or one per atom, such as 1, -1",
                help="Unpaired electrons on every atom of the starting density, negative for β spin: one number per atom (1, -1), or "
                     "atom:moment pairs with 0 for the others (1:1 4:-1). Opposite signs on two atoms lead to a broken-symmetry "
                     "(antiferromagnetic) singlet. They only choose where the SCF starts.")
        if spin_problem:
            st.caption(f":orange[{spin_problem}]")
        elif moments and st.session_state.ds_guess == "core":
            st.caption(":orange[The Core guess does not use the starting moments; choose SANO under Advanced for them.]")
        elif spin_polarized and multiplicity == 1 and not moments:
            st.caption("Without starting moments, both spins usually end in the same orbitals, which is the closed shell. Enter moments of "
                       "opposite signs on two atoms for a broken-symmetry singlet.")

        st.markdown("##### 2 · Method")
        method_left, method_right = st.columns(2)
        method_left.selectbox(
            "Functional", functional_choices, key="ds_xc", on_change=functional_changed,
            format_func=lambda k: k if FUNCTIONAL_INFO[k][0] == k else f"{k} · {FUNCTIONAL_INFO[k][0]}",
            help="The exchange–correlation approximation; type to search the list. Families climb Jacob's ladder: LDA → GGA → "
                 "meta-GGA → hybrid. RS hybrids (range-separated) change the share of exact exchange with distance; VV10 and rVV10 "
                 "add nonlocal correlation, which describes dispersion. See Learn." + hidden_text,
        )
        method_right.selectbox(
            "Basis set", BASIS_SETS, key="ds_basis", on_change=_store, args=("ds_basis",),
            help="Gaussian functions that build the orbitals. Larger sets are more accurate and slower."
                 + (f" The hosted app allows up to {deployment.HOSTED_LIMITS['basis_functions']} basis functions." if deployment.hosted() else ""),
        )
        st.caption(f"{FUNCTIONAL_INFO[xc_now][2]} **Basis:** {BASIS_INFO[st.session_state.ds_basis]}")
        if functional_needs(xc_now):
            st.caption(f":orange[{xc_now} needs {functional_needs(xc_now)}, which is not installed here: saved results can be shown, "
                       "but it cannot run.]")
        ao_col, adv_col = st.columns([1, 1], vertical_alignment="bottom")
        ao_col.radio(
            "Atomic orbitals", ["SAO", "CAO"], key="ds_ao", on_change=_store, args=("ds_ao",), horizontal=True,
            help="SAO: spherical (pure) functions — 5 d and 7 f components. CAO: Cartesian — 6 d and 10 f components.",
        )
        is_hf = xc_now == "HF"
        with adv_col.popover("Advanced", icon=":material/tune:", use_container_width=True):
            st.toggle("Density fitting (RI)", key="ds_df", on_change=_store, args=("ds_df",),
                      help="On: the density is expanded in an auxiliary basis, which makes the Coulomb term and the exact exchange of "
                           "HF and hybrids much faster, with a very small error. Off: exact four-center integrals; slower, and heavy "
                           "for large molecules.")
            st.text_input("Auxiliary basis", key="ds_aux", on_change=_store, args=("ds_aux",), disabled=not st.session_state.ds_df,
                          help="The basis for density fitting. def2-universal-jfit is made for the Coulomb term; HF and hybrids also "
                               "fit the exact exchange and use def2-universal-jkfit. Not used when density fitting is off.")
            st.slider("Integration grid level", 0, 5, key="ds_grid", on_change=_store, args=("ds_grid",), disabled=is_hf,
                      help="Accuracy of the numerical grid for the XC energy: 0 is coarsest, 5 finest. Not used for HF.")
            st.radio("Initial guess", ["sano", "core"], key="ds_guess", on_change=_store, args=("ds_guess",), horizontal=True,
                     format_func=lambda v: "SANO" if v == "sano" else "Core",
                     help="SANO: superposition of atomic natural orbitals. Core: diagonalize the core Hamiltonian.")
            st.number_input("Convergence criterion (Ha)", min_value=1e-8, max_value=1e-3, key="ds_conv", format="%.1e",
                            on_change=_store, args=("ds_conv",), help="SCF stops when the energy changes by less than this between iterations.")
            st.number_input("Max iterations", min_value=1, max_value=deployment.limit("scf_iterations"), key="ds_maxit",
                            on_change=_store, args=("ds_maxit",))
            st.number_input("Level shift (Ha)", min_value=0.0, max_value=2.0, step=0.1, format="%.2f", key="ds_level_shift",
                            on_change=_store, args=("ds_level_shift",),
                            help="Raises the empty orbitals while the SCF iterates, which stops oscillations when the gap is small, as in "
                                 "transition metals and many open shells. Try 0.3 when an SCF does not converge. The converged energy does "
                                 "not contain it.")
            st.number_input("Damping", min_value=0.0, max_value=0.9, step=0.1, format="%.2f", key="ds_damping",
                            on_change=_store, args=("ds_damping",),
                            help="Fraction of the previous density that is mixed into the new one until the energy changes by less than "
                                 "1e-3 Ha. Try 0.3 when an SCF oscillates. It does not change the converged energy.")
            st.markdown("**D3 dispersion**")
            st.radio("Damping", list(D3_DAMPING_LABELS), key="ds_d3_damping", on_change=_store, args=("ds_d3_damping",),
                     format_func=lambda v: D3_DAMPING_LABELS[v] + ("" if v in d3_choices else " (no parameters)"),
                     disabled=not d3_on, help="How the D3 correction is switched off at short range. BJ is the usual choice.")
            st.checkbox("Three-body term (ATM)", key="ds_d3_atm", on_change=_store, args=("ds_d3_atm",), disabled=not d3_on,
                        help="Adds the Axilrod–Teller–Muto three-body dispersion; small for small molecules.")
        switch_left, switch_right = st.columns(2)
        switch_left.toggle(
            "D3 dispersion", key="ds_d3", on_change=_store, args=("ds_d3",), disabled=not d3_installed,
            help="Grimme's DFT-D3 correction for London dispersion, added after the SCF (energy and forces). "
                 "Damping options are under Advanced. Not every functional has D3 parameters, and those with VV10 or rVV10 "
                 "already describe dispersion." if d3_installed else
                 "Needs the dftd3 package (pip install dftd3, or conda install -c conda-forge dftd3-python), which is not installed here.",
        )
        switch_right.toggle(
            "GPU", key="ds_gpu", on_change=_store, args=("ds_gpu",),
            help="Run on an NVIDIA GPU through CuPy. Where there is none (as on the hosted app), calculations still run on the "
                 "CPU, and the downloadable scripts are written for the GPU.",
        )
        if st.session_state.ds_d3 and has_nonlocal_correlation(xc_now) and d3_installed:
            st.caption(f":orange[{xc_now} already describes dispersion through its nonlocal correlation, so D3 is not added.]")
        elif st.session_state.ds_d3 and not d3_choices and d3_installed:
            st.caption(f":orange[{xc_now} has no D3 parameters, so no dispersion correction is applied. "
                       "Pick a functional that has them, such as PBE or B3LYP.]")
        elif not d3_installed:
            st.caption("D3 dispersion needs the `dftd3` package, which is not installed on this machine.")
        if gpu_wanted and cpu_reason(settings):
            st.caption(f":material/memory: GPU is on, but {cpu_reason(settings)}: calculations run on the **CPU**. "
                       "The downloadable scripts ask for the GPU.")
        elif gpu_wanted:
            st.caption(f":material/memory: Calculations run on the GPU: {gpu_reason}.")
        grid_text = "no grid (HF)" if is_hf else f"grid {st.session_state.ds_grid}"
        d3_text = f" · D3: {D3_DAMPING_LABELS[d3_damping].split(', ')[1]}{' + ATM' if st.session_state.ds_d3_atm else ''}" if d3_on else ""
        ri_text = f"RI with {st.session_state.ds_aux}" if st.session_state.ds_df else "no density fitting"
        help_text = "".join(f" · {name} {settings[key]:g}{unit}" for key, name, unit in
                            (("level_shift", "level shift", " Ha"), ("damping", "damping", "")) if settings[key])
        st.caption(f"⚙ {ri_text} · {grid_text} · {'SANO' if st.session_state.ds_guess == 'sano' else 'Core'} guess · "
                   f"ΔE < {float(st.session_state.ds_conv):.0e} Ha · ≤ {st.session_state.ds_maxit} iterations{help_text}{d3_text}")

        st.markdown("##### 3 · Run")
        st.radio("Task", TASKS, key="ds_task", on_change=_store, args=("ds_task",), horizontal=True,
                 help="Single point: the energy and properties of the structure as it is. Optimize geometry: move the atoms "
                      "downhill along the forces until they vanish, then compute the energy and properties there.")
        optimizing = st.session_state.ds_task == TASKS[1]
        if optimizing:
            opt_cols = st.columns([1.3, 1, 1])
            opt_cols[0].selectbox("Optimizer", list(OPTIMIZERS), key="ds_optimizer", on_change=_store, args=("ds_optimizer",),
                                  help="ASE optimizers. LBFGS is a good default; FIRE is robust for rough starting structures.")
            opt_cols[1].number_input("Max force (eV/Å)", min_value=0.001, max_value=0.1, step=0.005, format="%.3f", key="ds_fmax",
                                     on_change=_store, args=("ds_fmax",), help="Converged when every atom's force is below this.")
            opt_cols[2].number_input("Max cycles", min_value=1, max_value=deployment.limit("optimization_cycles"), key="ds_max_cycles",
                                     on_change=_store, args=("ds_max_cycles",),
                                     help=f"The hosted app allows up to {MAX_OPTIMIZATION_CYCLES} cycles; run the GUI locally for more."
                                     if deployment.hosted() else "The optimization stops after this many cycles, converged or not.")
            st.caption(OPTIMIZER_HELP[st.session_state.ds_optimizer]
                       + (f" The hosted app allows {MAX_OPTIMIZATION_CYCLES} cycles and {deployment.HOSTED_LIMITS['basis_functions']} "
                          f"basis functions; [run the GUI locally]({GUI_GITHUB_URL}) (`{deployment.INSTALL_COMMAND}`) for longer optimizations." if deployment.hosted() else ""))
            if multiplicity is None:
                st.caption("The SCF finds the multiplicity for the starting structure, and every step of the path keeps it.")
        also_choices = ["Forces", "Dipole", "HOMO & LUMO", "Density", *(["Spin density"] if spin_polarized else []),
                        "Charges", "Bonds & lone pairs"]
        st.session_state.ds_also = [item for item in st.session_state.ds_also or [] if item in also_choices]
        st.pills("Then compute at the optimized structure" if optimizing else "Also compute after the SCF", also_choices,
                 selection_mode="multi", key="ds_also", on_change=_store, args=("ds_also",),
                 help="Selected properties are computed right after the SCF. You can also add them later from the tabs.")
        if LOCAL:
            duplicate = st.session_state.get("ds_duplicate")
            if duplicate and duplicate["fingerprint"] != (fp_opt if optimizing else fp_scf):
                st.session_state.pop("ds_duplicate")  # the settings changed since
                duplicate = None
            if duplicate:
                render_duplicate(duplicate)
        st.button("Optimize geometry" if optimizing else "Run SCF", icon=":material/route:" if optimizing else ":material/play_arrow:",
                  type="primary", use_container_width=True, disabled=atoms is None or spin_problem is not None, on_click=queue_run)
        if LOCAL and not st.session_state.get("ds_duplicate"):
            done_before = local_mode.duplicates(runs, "optimize" if optimizing else "scf", fp_scf, fp_opt)
            if done_before:
                latest = done_before[-1]
                st.caption(f":material/history: {'This optimization' if optimizing else 'This calculation'} is already "
                           f"{'saved' if latest['state'] == 'done' else latest['state']} as **Run {latest['number']}**; "
                           "running it again asks first and never overwrites it.")

    # ------------------------------------------------------------ results
    (summary_tab, optimization_tab, orbitals_tab, bonds_tab, charges_tab, spin_tab, convergence_tab, forces_tab, dipole_tab,
     data_tab, history_tab, learn_tab) = st.tabs([
        ":material/insights: Summary", ":material/route: Optimization", ":material/stacked_line_chart: Orbitals",
        ":material/join_inner: Bonds & lone pairs", ":material/add_circle: Charges", ":material/swap_vert: Spin",
        ":material/trending_down: Convergence", ":material/arrow_outward: Forces", ":material/north_east: Dipole",
        ":material/description: Data", ":material/history: History", ":material/school: Learn"])
    need_run = "Run the SCF to see this. Everything here uses the saved result, so changing plots never repeats the SCF."

    with summary_tab:
        if result is None:
            st.info(need_run)
        else:
            if dft.converged:
                st.success(f"SCF converged in {dft.niter} iterations ({result['elapsed']:.2f} s).", icon=":material/check_circle:")
            else:
                st.warning(f"SCF did not converge in {dft.niter} iterations. Properties from this density may be inaccurate; forces require "
                           f"convergence. {open_shell.convergence_hint()}")
            if result.get("gpu_requested") and not result.get("ran_on_gpu"):
                st.info(f"This calculation ran on the **CPU**, not a GPU: {cpu_reason(result['settings']) or 'the GPU could not be used'}. "
                        "The input script under Data asks for the GPU.", icon=":material/memory:")
            st.radio("Energy unit", list(HARTREE_IN), key="ds_unit", on_change=_store, args=("ds_unit",), horizontal=True)
            unit = st.session_state.ds_unit
            first = st.columns(2)
            first[0].metric("Total energy", energy_text(result["energy"], unit),
                            help="Includes the D3 dispersion energy." if settings["dispersion"] else None)
            gap = open_shell.gap(dft)
            first[1].metric("HOMO–LUMO gap", "N/A" if gap is None else f"{gap:.4f} eV",
                            help="Between the highest occupied and the lowest empty orbital of both spins together." if polarized else None)
            second = st.columns(3)
            second[0].metric("SCF iterations", f"{dft.niter}")
            second[1].metric("Wall time", f"{result['elapsed']:.2f} s")
            second[2].metric("Basis functions", f"{result['basis'].bfs_nao}")
            if polarized:
                spin_metrics(st.columns([1.6, 1, 1]), dft, result["settings"])
            extra = []
            if result["settings"]["dispersion"]:
                extra.append(("D3 dispersion", energy_text(result.get("dispersion_energy", 0.0), unit, 6)))
            if result["dipole"] is not None:
                extra.append(("Dipole |μ|", f"{np.linalg.norm(result['dipole']) * AU_TO_DEBYE:.4f} D"))
            if result["forces"] is not None:
                extra.append(("Largest |F|", f"{np.linalg.norm(result['forces'], axis=1).max():.2e} Ha/Bohr"))
            if extra:
                for column, (label, value) in zip(st.columns(len(extra)), extra):
                    column.metric(label, value)
            components = [
                ("Kinetic", dft.Kinetic_energy), ("Nuclear–electron", dft.Nuc_energy), ("Coulomb (J)", dft.J_energy),
                ("Exchange–correlation", dft.XC_energy), ("Nuclear repulsion", dft.Nuclear_repulsion_energy),
                ("Exact exchange", getattr(dft, "Exx_energy", 0.0)), ("ECP", getattr(dft, "ECP_energy", 0.0)),
            ]
            if getattr(dft, "NLC_energy", None):
                components.insert(4, ("Nonlocal correlation", dft.NLC_energy))
            if result["settings"]["dispersion"]:
                components.append(("Dispersion (D3)", result.get("dispersion_energy", 0.0)))
            st.markdown("**Energy components**")
            table = pd.DataFrame({
                "Component": [name for name, _ in components],
                f"Energy ({unit})": ["N/A" if value is None else f"{value * HARTREE_IN[unit]:.8f}" for _, value in components],
            })
            st.dataframe(table, hide_index=True, use_container_width=True)
            shown = [(name, value * HARTREE_IN[unit]) for name, value in components if value is not None and abs(value) > 0]
            bars = go.Figure(go.Bar(
                x=[value for _, value in shown], y=[name for name, _ in shown], orientation="h",
                marker_color=["#4c78a8" if value < 0 else "#e45756" for _, value in shown],
                hovertemplate="%{y}: %{x:.6f} " + unit + "<extra></extra>",
            ))
            bars.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title=f"Energy ({unit})", yaxis=dict(autorange="reversed"))
            st.plotly_chart(bars, use_container_width=True)
            st.caption("Negative (blue) terms bind the molecule; positive (red) terms oppose binding. They add up to the total energy.")
            if homo is not None:
                st.caption(" · ".join(f"{tag} ({open_shell.subject_name(orbital) if polarized else f'orbital {orbital}'}): "
                                      f"{open_shell.energy_of(dft, orbital) * HA_TO_EV:.4f} eV" for tag, orbital in (("HOMO", homo), ("LUMO", lumo))))
            saved = result["settings"]
            state_text = open_shell.describe(saved, found_multiplicity)
            st.caption(f"Completed calculation: {state_text + ' · ' if state_text else ''}{saved['xc_functional']}{'-D3' if saved['dispersion'] else ''} · {saved['basis_set']} · "
                       f"{'SAO' if saved['use_sao_basis'] else 'CAO'} · grid {saved['grid_level']} · {saved['initial_guess'].upper()} guess · "
                       f"{'density fitting' if density_fitting(saved) else 'no density fitting'} · "
                       + "".join(f"{name} {saved[key]:g} · " for key, name in (("level_shift", "level shift"), ("damping", "damping")) if saved.get(key)) +
                       f"ran on the {device_text(result.get('ran_on_gpu'))}")
            if LOCAL:
                shown = result["run"]
                st.caption(f":material/folder: Run {shown['number']} of **{project.name}** · "
                           f"{(shown.get('created') or '')[:16].replace('T', ' ')}"
                           + (f" · PyFock {result['pyfock_version']}" if result.get("pyfock_version") else "")
                           + f" · `{result['path'].name}` (files under **Data**)")

    with optimization_tab:
        if opt is None:
            st.info("Choose **Optimize geometry** under *3 · Run* to relax the structure. Every cycle computes the energy and "
                    "the forces with PyFock; an ASE optimizer moves the atoms until the largest force drops below the target. "
                    "The path appears in the 3D view, where you can step through it or play it.")
        else:
            records = pd.DataFrame(opt["records"])
            last = records.iloc[-1]
            cycles = int(last["Cycle"])
            target = opt["settings"]["fmax"]
            if opt["converged"]:
                st.success(f"Converged in {cycles} cycles: every force is below {target:.3f} eV/Å.", icon=":material/check_circle:")
            else:
                st.warning(f"Not converged within {opt['settings']['max_cycles']} cycles (target {target:.3f} eV/Å). "
                           "Start a new optimization from this structure"
                           + (f", or [run the GUI locally]({GUI_GITHUB_URL}) (`{deployment.INSTALL_COMMAND}`) for more cycles." if deployment.hosted() else
                              ", or raise *Max cycles* under *3 · Run*."))
            if not trajectory_shown:
                st.caption(":material/info: The current molecule is not this optimization's result, so the 3D view does not show its path.")
            if opt.get("gpu_requested") and not opt.get("ran_on_gpu"):
                st.caption(f":material/memory: The optimization ran on the **CPU** ({cpu_reason(opt['settings']) or 'the GPU could not be used'}); "
                           "the script below asks for the GPU.")
            metrics = st.columns(2) + st.columns(2)  # two rows: four in one are cut off beside the 3D view
            metrics[0].metric("Final energy", f"{last['Energy (eV)']:.6f} eV")
            metrics[1].metric("Energy change", f"{(last['Energy (eV)'] - records.iloc[0]['Energy (eV)']) * 1000:.2f} meV",
                              help="Final minus starting energy: how much the relaxation lowered the energy.")
            metrics[2].metric("Final max |F|", f"{last['Maximum Force (eV/Å)']:.4f} eV/Å")
            metrics[3].metric("Cycles · time", f"{cycles} · {opt['elapsed']:.1f} s")
            o = opt["settings"]
            state_text = open_shell.describe(o, opt.get("multiplicity"))
            st.caption(f"{state_text + ' · ' if state_text else ''}{o['xc_functional']}{'-D3' if o['dispersion'] else ''}/{o['basis_set']} · {opt['basis_functions']} basis functions · "
                       f"{o['optimizer']} optimizer · {opt['force_method']} forces · ran on the {device_text(opt.get('ran_on_gpu'))}")
            figure = make_subplots(specs=[[{"secondary_y": True}]])
            figure.add_trace(go.Scatter(x=records["Cycle"], y=records["Energy (eV)"], mode="lines+markers", name="Energy",
                                        line=dict(color="#4c78a8", width=2)), secondary_y=False)
            figure.add_trace(go.Scatter(x=records["Cycle"], y=records["Maximum Force (eV/Å)"], mode="lines+markers", name="Max force",
                                        line=dict(color="#e45756", width=2)), secondary_y=True)
            figure.add_hline(y=target, line_dash="dot", line_color="#54a24b", secondary_y=True)
            # add_hline would tie its label to the energy axis, which then stretches to 0 eV; a log axis places labels by exponent.
            figure.add_annotation(text="force target", x=1, xref="x domain", xanchor="right", y=math.log10(target), yref="y2",
                                  yanchor="bottom", showarrow=False)
            figure.update_xaxes(title_text="Cycle", dtick=1)
            figure.update_yaxes(title_text="Energy (eV)", secondary_y=False)
            figure.update_yaxes(title_text="Max force (eV/Å)", secondary_y=True, type="log")
            figure.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                                 legend=dict(orientation="h", y=1.15))
            st.plotly_chart(figure, use_container_width=True)
            st.dataframe(records.style.format({"Energy (eV)": "{:.8f}", "Maximum Force (eV/Å)": "{:.6f}"}),
                         hide_index=True, use_container_width=True)
            buttons = st.columns(2)
            buttons[0].button("Restore starting structure", icon=":material/undo:", use_container_width=True,
                              on_click=restore_start_structure, help="Make the structure the optimization started from the molecule again.")
            buttons[1].button("Use optimized structure", icon=":material/check:", use_container_width=True, disabled=trajectory_shown,
                              on_click=use_optimized_structure, help="Make the optimized structure the molecule again.")
            final_positions = opt["frames"][-1]["positions"]
            with st.expander("Optimized coordinates"):
                st.dataframe(pd.DataFrame({"Atom": [f"{s}{i + 1}" for i, s in enumerate(opt["symbols"])],
                                           "x (Å)": final_positions[:, 0], "y (Å)": final_positions[:, 1], "z (Å)": final_positions[:, 2]})
                             .style.format({"x (Å)": "{:.6f}", "y (Å)": "{:.6f}", "z (Å)": "{:.6f}"}),
                             hide_index=True, use_container_width=True)
                st.code(opt["final_xyz"], language="text")
            script = optimization_script(opt, gpu_wanted)
            if LOCAL:
                local_mode.show_file_message()
                for name, label in (("optimized_structure.xyz", "Optimized structure (XYZ)"),
                                    ("optimized_structure.extxyz", "Optimized structure with energy and forces (extXYZ)"),
                                    ("trajectory.extxyz", "Trajectory: every frame with its energy and forces (extXYZ)"),
                                    ("optimize.py", "PyFock + ASE script that repeats this optimization")):
                    row = st.columns([4, 1.3, 0.6], vertical_alignment="center")
                    row[0].markdown(f"{label}  \n`optimization/{name}`")
                    local_mode.file_buttons(opt["path"] / name, f"opt_{name}", columns=[row[1], row[2]])
            else:
                downloads = st.columns(2)
                downloads[0].download_button("Optimized structure (XYZ)", opt["final_xyz"], "optimized_geometry.xyz", "chemical/x-xyz",
                                             icon=":material/download:", use_container_width=True)
                downloads[1].download_button("Optimized structure (extXYZ)", opt["optimized_extxyz"], "optimized_geometry.extxyz",
                                             "chemical/x-extxyz", icon=":material/download:", use_container_width=True)
                downloads = st.columns(2)
                downloads[0].download_button("Trajectory (extXYZ)", opt["trajectory_extxyz"], "optimization_trajectory.extxyz",
                                             "chemical/x-extxyz", icon=":material/download:", use_container_width=True,
                                             help="Every frame with its energy and the three force components of every atom.")
                downloads[1].download_button("Optimization script", script, "pyfock_geometry_optimization.py", "text/x-python",
                                             icon=":material/download:", use_container_width=True,
                                             help="PyFock + ASE script that repeats this optimization" + (" on a GPU." if gpu_wanted else "."))
            with st.expander("Optimization script"):
                st.code(script, language="python")
            with st.expander("ASE optimizer log"):
                st.code(opt["optimizer_log"] or "No optimizer log was produced.")
            with st.expander("PyFock output"):
                st.code(strip_ansi(opt["pyfock_log"]) or "No PyFock output was captured.")

    with orbitals_tab:
        if result is None:
            st.info(need_run)
        else:
            orbital_names = open_shell.orbitals(dft)
            if st.session_state.ds_orbital not in orbital_names:  # nothing chosen yet, or an orbital of another calculation
                st.session_state.ds_orbital = homo if homo is not None else orbital_names[0]
            selected = st.session_state.ds_orbital
            diagram, energies_ev, occupations = go.Figure(), {}, {}
            for spin, energies, filled in open_shell.channels(dft):
                # One column of levels, or two for the α and the β orbitals.
                center = {None: 0.0, "alpha": -1.6, "beta": 1.6}[spin]
                spacing, size = (0.9, 36) if spin is None else (0.55, 22)
                levels, count = energies * HA_TO_EV, len(energies)
                names = [open_shell.orbital_id(spin, i) for i in range(count)]
                energies_ev.update(zip(names, levels))
                occupations.update(zip(names, filled))
                xs, start = np.zeros(count), 0
                while start < count:  # place (near-)degenerate levels side by side
                    end = start
                    while end + 1 < count and abs(levels[end + 1] - levels[start]) < 0.01:
                        end += 1
                    width = end - start + 1
                    xs[start:end + 1] = center + (np.arange(width) - (width - 1) / 2) * spacing
                    start = end + 1
                colors = ["#ff4b4b" if name == selected else "#4c78a8" if occ > 1e-8 else "#9aa0a6" for name, occ in zip(names, filled)]
                symbol = open_shell.SYMBOLS.get(spin, "")
                diagram.add_trace(go.Scatter(
                    x=xs, y=levels, mode="markers", hoverinfo="skip",
                    marker=dict(symbol="line-ew-open", size=size, color=colors,
                                line=dict(width=[5 if name == selected else 3 for name in names], color=colors)),
                    unselected=dict(marker=dict(opacity=1)),
                ))
                # Plotly counts a click anywhere within a marker's size as a hit and keeps the last such point, so the wide
                # markers above would give a neighbouring level. Small invisible ones along each level take the click instead.
                offsets = np.linspace(-0.2, 0.2, 7) * size / 36
                diagram.add_trace(go.Scatter(
                    x=(xs[:, None] + offsets).ravel(), y=np.repeat(levels, len(offsets)), mode="markers",
                    customdata=np.repeat(names, len(offsets)).tolist(),
                    text=np.repeat([f"{symbol} MO {i}".strip() for i in range(count)], len(offsets)).tolist(),
                    marker=dict(size=2, opacity=0), selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0)),
                    hovertemplate="%{text} · %{y:.3f} eV<extra></extra>",
                ))
                if spin is not None:
                    diagram.add_annotation(x=center, y=0.0, yref="paper", yanchor="top", showarrow=False, font=dict(size=13),
                                           text=f"{symbol} · {int(round(filled.sum()))} electrons")
                for index, name in enumerate(names):
                    if orbital_labels[name] in ("HOMO", "LUMO"):
                        side = -1 if spin == "alpha" else 1  # beside the levels, on the outer side of the two columns
                        reach = np.abs(xs[np.abs(levels - levels[index]) < 0.01] - center).max()
                        diagram.add_annotation(x=center + side * (reach + (0.7 if spin is None else 0.4)), y=levels[index], text=orbital_labels[name],
                                               showarrow=False, xanchor="left" if side > 0 else "right", font=dict(size=12))
            if homo is not None:
                low, high = energies_ev[homo] - 12, energies_ev[lumo] + 8
                diagram.update_yaxes(range=[max(low, min(energies_ev.values()) - 1), min(high, max(energies_ev.values()) + 1)])
            diagram.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=30 if polarized else 10), showlegend=False,
                                  xaxis=dict(visible=False, range=[-3.2, 3.2]), yaxis_title="Orbital energy (eV)",
                                  clickmode="event+select", hovermode="closest")
            st.plotly_chart(diagram, use_container_width=True, key="ds_mo_plot", on_select=pick_orbital_from_plot, selection_mode="points")
            st.caption("Blue: occupied · grey: empty · red: selected. Click a level to select it; drag a box to zoom, double-click to zoom out.")
            if polarized:
                st.caption("Every orbital holds one electron. The two spins feel different potentials, so an α level and its β partner "
                           "have different energies; HOMO and LUMO are marked for each spin.")
            st.selectbox("Orbital", orbital_names, key="ds_orbital", on_change=_store, args=("ds_orbital",),
                         format_func=lambda i: f"{orbital_name(i, orbital_labels)} · {energies_ev[i]:.3f} eV · occupation {occupations[i]:g}")
            st.slider("Cube resolution (points per axis)", 30, deployment.CUBE_RESOLUTION_MAX[deployment.mode()], key="ds_res", on_change=_store, args=("ds_res",),
                      help="More points give smoother surfaces but take longer and make larger files.")
            buttons = [*st.columns(2), *st.columns(2)] if polarized else st.columns(3)
            buttons[0].button("Show orbital", icon=":material/blur_on:", use_container_width=True,
                              on_click=queue, args=({"kind": "cube", "orbital": selected},))
            buttons[1].button("HOMO & LUMO", icon=":material/compare_arrows:", use_container_width=True, disabled=homo is None,
                              on_click=queue, args=({"kind": "homo_lumo"},))
            buttons[2].button("Density", icon=":material/bubble_chart:", use_container_width=True,
                              on_click=queue, args=({"kind": "cube", "orbital": None},))
            if polarized:
                buttons[3].button("Spin density", icon=":material/swap_vert:", use_container_width=True, key="ds_spin_density_orbitals",
                                  on_click=queue, args=({"kind": "cube", "orbital": open_shell.SPIN_DENSITY},))
            st.caption("Surfaces open in the 3D view, whose menu switches between them; its iso and opacity sliders update instantly.")
            st.caption("These orbitals usually spread over the whole molecule. **Bonds & lone pairs** turns the occupied ones into orbitals "
                       "that sit on single bonds and atoms.")
            if result["cube_order"]:
                st.markdown("**Generated surfaces**")
                for key in reversed(result["cube_order"]):
                    index, resolution = key
                    name = surface_name(key, orbital_labels)
                    row = st.columns([5, 1, 1], vertical_alignment="center")
                    row[0].write(name)
                    row[1].button("", icon=":material/visibility:", key=f"ds_show_{index}_{resolution}", help=f"Show {name} in the 3D view",
                                  on_click=focus_surface, args=(key, result["run"]["id"]) if LOCAL else (key,))
                    filename = open_shell.cube_filename(*key)
                    if not LOCAL:
                        row[2].download_button("", result["cubes"][key], filename, icon=":material/download:",
                                               key=f"ds_cube_{index}_{resolution}", help=f"Download {filename}")
                    elif local_mode.client_is_local():
                        row[2].button("", icon=":material/folder_open:", key=f"ds_cube_{index}_{resolution}",
                                      help=f"Show cubes/{filename} in {local_mode.file_manager_name()}",
                                      on_click=local_mode._file_action, args=(local_mode.reveal, str(result["cubes"].path(key))))
                if LOCAL:
                    local_mode.show_file_message()
            with st.expander("All orbital energies"):
                mo_table = open_shell.orbital_table(dft)
                st.dataframe(mo_table, hide_index=True, use_container_width=True, height=300)
                if LOCAL:
                    local_mode.file_buttons(result["path"] / "orbital_energies.csv", "orbital_csv")
                else:
                    st.download_button("Orbital energies (CSV)", mo_table.to_csv(index=False), "orbital_energies.csv", "text/csv",
                                       icon=":material/download:")

    with bonds_tab:
        if result is None:
            st.info(need_run)
        else:
            symbols = atoms.get_chemical_symbols()
            st.markdown("The orbitals of an SCF spread over the whole molecule. Mixing the occupied ones with each other gives **localized "
                        "orbitals**, which look like the bonds and lone pairs of a Lewis structure. The energy and the density stay exactly the same.")
            st.radio("How to localize", list(analysis.SCHEMES), key="ds_loc_scheme", on_change=_store, args=("ds_loc_scheme",),
                     format_func=analysis.SCHEMES.get, captions=list(analysis.SCHEME_INFO.values()))
            st.toggle("Include the core orbitals", key="ds_loc_cores", on_change=_store, args=("ds_loc_cores",),
                      help="The innermost electrons of every atom take no part in bonding, so they are left out. Included, they are listed as "
                           "cores of their atoms.")
            note = analysis.scheme_note(st.session_state.ds_loc_scheme, st.session_state.ds_loc_cores, list(numbers))
            if note:
                st.caption(f":orange[{note}]")
            if localization is None:
                st.button("Find bonds and lone pairs", icon=":material/join_inner:", type="primary", key="ds_localize",
                          on_click=lambda: queue(localize_task()), help="Uses the finished SCF; takes seconds for small molecules.")
                others = [key for key in result.get("localized") or {}]
                if others:
                    st.caption("Already computed: " + ", ".join(analysis.key_name(key) for key in others) + ". Choose it above to see it again.")
            else:
                if not localization["converged"]:
                    st.warning("The localization did not converge, so these orbitals are not fully localized. "
                               + ("Leave the core orbitals out, or try another scheme." if localization["cores"] else "Try another scheme."),
                               icon=":material/warning:")
                found = analysis.counts(localization)
                titles = {"bond": "Bonds", "lone pair": "Lone pairs", "unpaired electron": "Unpaired", "delocalized": "Delocalized", "core": "Cores"}
                for column, (kind, count) in zip(st.columns(max(len(found), 3)), found.items()):
                    column.metric(titles[kind], count)
                if polarized:
                    st.caption("α and β electrons are localized separately, so each orbital holds **one** electron: a normal bond appears once "
                               "for α and once for β.")
                else:
                    st.caption("Each orbital holds two electrons. A double bond counts as two bonds, a triple bond as three.")
                order = [analysis.orbital_id(localization_key, o["spin"], o["number"]) for o in analysis.ordered(localization)]
                table = analysis.orbitals_table(localization, symbols)
                table_key = f"ds_loc_table_{result['run']['id'] if LOCAL else result.get('history_row')}_{localization_key}"
                st.dataframe(table[[c for c in table.columns if not c.startswith("Centre")]], hide_index=True, use_container_width=True, key=table_key,
                             on_select=lambda: draw_localized(table_key, order), selection_mode="single-row",
                             column_config={
                                 "Orbital": st.column_config.NumberColumn("No.", width="small", help="The number at its centre in the 3D view."),
                                 "On atoms": st.column_config.TextColumn(help="How much of the orbital sits on each atom (Mulliken populations)."),
                                 "Spread (Bohr²)": st.column_config.NumberColumn(format="%.2f", help="How far the orbital reaches from its centre: "
                                                                                                    "small is compact.")})
                st.caption("**Select a row** to draw that orbital in the 3D view. Its button **Orbital centres** shows where each one sits, with "
                           "the numbers of this table" + (" (α electrons)." if polarized else "."))
                to_draw = [name for name, o in zip(order, analysis.ordered(localization)) if o["type"] != "core"][:MAX_LOCALIZED_CUBES]
                buttons = st.columns(2)
                buttons[0].button(f"Draw all {len(to_draw)}", icon=":material/blur_on:", use_container_width=True, key="ds_loc_draw_all",
                                  on_click=lambda: queue(*({"kind": "cube", "orbital": name} for name in reversed(to_draw))), disabled=not to_draw,
                                  help="Computes a surface for every orbital but the cores, at the cube resolution chosen under Orbitals. "
                                       "The menu of the 3D view switches between them.")
                stem = analysis.file_stem(localization_key)
                if LOCAL:
                    with buttons[1]:
                        local_mode.file_buttons(result["path"] / "localized_orbitals" / f"{stem}.csv", "localized_csv", columns=[st.container()])
                else:
                    buttons[1].download_button("Table (CSV)", table.to_csv(index=False), f"localized_orbitals_{stem}.csv", "text/csv",
                                               icon=":material/download:", use_container_width=True)
            with st.expander("What the three schemes do"):
                st.markdown("The density does not change when the occupied orbitals are mixed by an orthogonal matrix, so there are many equally "
                            "valid sets of orbitals. Each scheme picks the one that is most localized by its own measure:")
                st.latex(r"\text{Pipek–Mezey: } \max \sum_i\sum_A \left(Q_A^{ii}\right)^2 \qquad \text{Boys: } \min \sum_i \langle \phi_i|\,|\mathbf r-\mathbf r_i|^2|\phi_i\rangle \qquad \text{Edmiston–Ruedenberg: } \max \sum_i (ii|ii)")
                st.markdown("$Q_A^{ii}$ is the Mulliken population of orbital *i* on atom A, $\\mathbf r_i$ the centre of the orbital, and $(ii|ii)$ its "
                            "electron repulsion with itself.\n"
                            "- **σ** bonds are symmetric around the line between the atoms, **π** bonds have a node along it, and **bent** bonds "
                            "are mixtures: Boys turns a double bond into two of them.\n"
                            "- Localized orbitals have no orbital energies of their own, and the number of bonds found is not a measured bond order.\n"
                            "- In an aromatic ring no single Lewis structure is right: the π electrons stay **delocalized** over several atoms, or "
                            "the scheme picks one of several equivalent patterns.")
                st.markdown(f"[Localized orbitals in the PyFock documentation]({DOCS_URL}/{analysis.LOCALIZATION_GUIDE})")

    with charges_tab:
        if result is None:
            st.info(need_run)
        else:
            symbols = atoms.get_chemical_symbols()
            st.markdown("Atomic charges say which atoms have more or fewer electrons than a neutral atom. There is no unique way to divide the "
                        "electrons among the atoms, so compare charges only within **one** method.")
            missing_methods = [m for m in analysis.CHARGE_METHODS if m not in charge_methods]
            if charge_method is None:
                st.pills("Methods", list(analysis.CHARGE_METHODS), selection_mode="multi", key="ds_charge_methods", on_change=_store,
                         args=("ds_charge_methods",), format_func=analysis.CHARGE_METHODS.get, help="With several methods you can compare them side by side.")
                st.button("Compute charges", icon=":material/add_circle:", type="primary", key="ds_compute_charges",
                          on_click=queue_charges, disabled=not st.session_state.ds_charge_methods, help="Uses the finished SCF; takes seconds for small molecules.")
            else:
                for column, method in zip(st.columns(3), missing_methods):
                    column.button(f"Add {analysis.CHARGE_METHODS[method]}", icon=":material/add:", use_container_width=True, key=f"ds_add_charges_{method}",
                                  on_click=queue, args=({"kind": "charges", "method": method},), help=analysis.CHARGE_INFO[method])
                if len(charge_methods) > 1:
                    st.session_state.ds_charge_view = charge_method
                    st.radio("Show in the chart and the 3D view", charge_methods, key="ds_charge_view", on_change=_store, args=("ds_charge_view",),
                             format_func=analysis.CHARGE_METHODS.get, horizontal=True)
                name, entry = analysis.CHARGE_METHODS[charge_method], result["charges"][charge_method]
                values = np.asarray(entry["charges"])
                names = [f"{symbol}{i + 1}" for i, symbol in enumerate(symbols)]
                st.caption(f"**{name}:** {analysis.CHARGE_INFO[charge_method]}")
                if charge_method in analysis.BASIS_SENSITIVE and result["settings"]["basis_set"] in analysis.LARGE_BASIS_SETS:
                    st.caption(f":orange[{name} charges become unreliable in large or diffuse basis sets such as {result['settings']['basis_set']}. "
                               "Trust Bader charges here, or use a smaller basis set.]")
                if np.abs(values).max() < 0.005:
                    st.markdown("All atoms are **neutral** within 0.005 e.")
                else:
                    st.markdown(f"Most negative: {analysis.extreme(values, names, -1)} · most positive: {analysis.extreme(values, names, 1)}")
                bars = go.Figure(go.Bar(x=names, y=values, marker_color=[NEGATIVE_CHARGE if v < 0 else POSITIVE_CHARGE for v in values],
                                        hovertemplate="%{x}: %{y:+.3f} e<extra>" + name + "</extra>"))
                bars.add_hline(y=0, line_width=1, line_color="#9aa0a6")
                bars.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=f"{name} charge (e)", bargap=0.45,
                                   xaxis=dict(type="category"))
                st.plotly_chart(bars, use_container_width=True, key="ds_charge_plot")
                st.caption(f"Red: electron-rich (negative) · blue: electron-poor (positive). The **Charges** button of the 3D view writes them on the atoms. "
                           f"They add up to {analysis.signed(values.sum())} e; the molecule's charge is {int(result['settings'].get('charge') or 0):+d}.".replace("+0.", "0."))
                if entry["unassigned_electrons"]:
                    st.caption(f":orange[{entry['unassigned_electrons']:.2f} electrons lie around a density maximum between the atoms and belong to no "
                               "atom, so these charges do not add up to the molecule's charge.]")
                table = analysis.charges_table(result["charges"], symbols)
                st.dataframe(table.style.format({column: "{:+.4f}" for column in table.columns if column != "Atom"}),
                             hide_index=True, use_container_width=True)
                if LOCAL:
                    local_mode.file_buttons(result["path"] / "atomic_charges.csv", "charges_csv")
                else:
                    st.download_button("Charges (CSV)", table.to_csv(index=False), "atomic_charges.csv", "text/csv", icon=":material/download:")
                if polarized:
                    st.caption("The spin populations are the unpaired electrons on every atom, with the same division of the electrons.")
            with st.expander("Which charges should I use?"):
                st.markdown("| Method | Good for | Watch out |\n|---|---|---|\n"
                            "| **Mulliken** | quick trends in one small basis set | changes strongly with the basis set |\n"
                            "| **Löwdin** | comparing with published Löwdin charges | also depends on the basis set |\n"
                            "| **Bader** | values that hardly depend on the basis set, ionic bonds | larger than the others; needs a density grid |")
                st.markdown("Compare the same method, functional and basis set across molecules. Look at trends and signs rather than at single numbers.")
                st.latex(r"q_A = Z_A - \sum_{\mu\in A}(\mathbf{DS})_{\mu\mu} \quad \text{(Mulliken)}")
                st.latex(r"q_A = Z_A - \sum_{\mu\in A}(\mathbf{S}^{1/2}\mathbf{D}\,\mathbf{S}^{1/2})_{\mu\mu} \quad \text{(Löwdin)}")
                st.latex(r"q_A = Z_A - \int_{\Omega_A}\rho(\mathbf r)\,d^3r \quad \text{(Bader)}")
                st.markdown("$Z_A$ is the nuclear charge (less the electrons that an effective core potential replaces), **D** the density matrix and **S** the "
                            "overlap matrix. Bader's region $\\Omega_A$ is the part of space whose density rises toward atom A.")
                st.markdown(f"[Atomic charges in the PyFock documentation]({DOCS_URL}/{analysis.CHARGES_GUIDE})")

    with spin_tab:
        if result is None:
            st.info(need_run)
        elif not polarized:
            st.info("This is a closed shell: every orbital holds one α and one β electron, so there is no spin density. For a radical, "
                    "a triplet or another open shell, set the charge and the **Spin state** under *1 · Molecule*.")
        else:
            spin_metrics(st.columns([1.6, 1, 1]), dft, result["settings"])
            ideal = open_shell.ideal_spin_square(found_multiplicity)
            if found_multiplicity == 1 and dft.S2 < 0.01:
                st.info("The SCF ended with the same orbitals for both spins, so this singlet is the closed shell. For a broken-symmetry "
                        "singlet, enter starting moments of opposite signs on two atoms.")
            elif found_multiplicity == 1:
                st.caption(f"⟨S²⟩ is {dft.S2:.3f} instead of 0: this is a broken-symmetry singlet, a mixture of the singlet and states of "
                           "higher spin, with α and β electrons in different places.")
            elif open_shell.contaminated(dft):
                st.caption(f":orange[Spin contamination: ⟨S²⟩ is {dft.S2:.3f}, but S(S+1) = {ideal:g} for a pure {open_shell.name(found_multiplicity)}. "
                           "States of higher spin are mixed in, which can shift energies and forces.] This is common with Hartree–Fock and with "
                           "several open shells; functionals with less exact exchange usually show less of it.")
            else:
                st.caption(f"⟨S²⟩ is close to S(S+1) = {ideal:g}, the value of a pure {open_shell.name(found_multiplicity)}: "
                           "there is little spin contamination.")
            gap = open_shell.gap(dft)
            if gap is not None and gap < 0:
                st.caption(":orange[An occupied orbital of one spin lies above an empty one of the other, so another multiplicity is probably "
                           "lower in energy. Try **Found by the SCF** as the spin state.]")
            st.caption("Gaps within each spin: " + " · ".join(
                f"{open_shell.SYMBOLS[spin]} {'none' if value is None else f'{value:.3f} eV'}" for spin, value in open_shell.spin_gaps(dft).items()))
            st.markdown("**Where the unpaired electrons are**")
            populations = open_shell.population_table(dft, atoms.get_chemical_symbols())
            spins = populations["Spin population"]
            bars = go.Figure(go.Bar(
                x=populations["Atom"], y=spins, marker_color=["#e45756" if value >= 0 else "#4c78a8" for value in spins],
                hovertemplate="%{x}: %{y:.3f} unpaired electrons<extra></extra>",
            ))
            bars.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Spin population", bargap=0.45,
                               xaxis=dict(type="category"))
            bars.add_hline(y=0, line_width=1, line_color="#9aa0a6")
            st.plotly_chart(bars, use_container_width=True, key="ds_spin_plot")
            st.caption("Mulliken spin populations: α minus β electrons on every atom, red for more α and blue for more β spin, as in the 3D view. "
                       "Their sum is the number of α minus that of β electrons.")
            st.button("Show spin density", icon=":material/swap_vert:", key="ds_spin_density", on_click=queue,
                      args=({"kind": "cube", "orbital": open_shell.SPIN_DENSITY},),
                      help="Computes the spin density at the cube resolution chosen under Orbitals and shows it in the 3D view.")
            with st.expander("Mulliken charges and spin populations"):
                st.dataframe(populations.style.format({"Mulliken charge": "{:+.4f}", "Spin population": "{:+.4f}"}),
                             hide_index=True, use_container_width=True)
                if LOCAL:
                    local_mode.file_buttons(result["path"] / "atomic_populations.csv", "populations_csv")
                else:
                    st.download_button("Populations (CSV)", populations.to_csv(index=False), "atomic_populations.csv", "text/csv",
                                       icon=":material/download:")
                st.caption("Mulliken populations divide the density by the basis functions of each atom, so they depend on the basis set.")
            with st.expander("What these numbers mean"):
                st.latex(r"\langle S^2\rangle = S_z(S_z+1) + N_\beta - \sum_{ij}^{\mathrm{occ}} |\langle \phi_i^\alpha|\phi_j^\beta\rangle|^2")
                st.latex(r"\rho_s(\mathbf r) = \rho_\alpha(\mathbf r) - \rho_\beta(\mathbf r)")
                st.latex(r"M_A = \sum_{\mu\in A}\left[(\mathbf D^\alpha-\mathbf D^\beta)\,\mathbf S\right]_{\mu\mu}")
                st.markdown(r"Here $S_z = (N_\alpha - N_\beta)/2$ for $N_\alpha \geq N_\beta$. When every β orbital has an identical α partner, the last "
                            "two terms cancel and ⟨S²⟩ is S(S+1); the difference measures how much states of other multiplicities are mixed in. "
                            r"The **spin density** $\rho_s$ is positive where α and negative where β electrons prevail, and $M_A$, the spin "
                            "population, is the part of it that belongs to atom A.")

    with convergence_tab:
        if result is None:
            st.info(need_run)
        else:
            energies = np.asarray(dft.scf_energies, dtype=float)
            iterations = np.arange(1, len(energies) + 1)
            changes = np.abs(np.diff(energies))
            figure = go.Figure(go.Scatter(x=iterations, y=energies, mode="lines+markers", name="Energy", line=dict(color="#4c78a8", width=2)))
            figure.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), title="Total energy per iteration",
                                 xaxis_title="Iteration", yaxis_title="Energy (Ha)", hovermode="x unified")
            st.plotly_chart(figure, use_container_width=True)
            if len(changes):
                steps = go.Figure(go.Scatter(x=iterations[1:], y=np.maximum(changes, 1e-16), mode="lines+markers", name="|ΔE|",
                                             line=dict(color="#e45756", width=2)))
                steps.add_hline(y=result["settings"]["conv_crit"], line_dash="dash", line_color="#9aa0a6",
                                annotation_text="convergence criterion", annotation_position="top right")
                steps.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Energy change |ΔE| (log scale)",
                                    xaxis_title="Iteration", yaxis_title="|ΔE| (Ha)", yaxis_type="log", hovermode="x unified")
                st.plotly_chart(steps, use_container_width=True)
                st.caption("The SCF stops once |ΔE| between two iterations drops below the criterion. DIIS extrapolation speeds this up.")
            scf_data = pd.DataFrame({"Iteration": iterations, "Energy (Ha)": energies})
            scf_data["ΔE (Ha)"] = scf_data["Energy (Ha)"].diff()
            with st.expander("Iteration table"):
                st.dataframe(scf_data, use_container_width=True, hide_index=True)

    with forces_tab:
        if result is None:
            st.info(need_run)
        elif result["forces"] is None:
            supported = forces_supported(dft)
            st.markdown("Forces are the negative gradient of the energy with respect to each nuclear position: they show where every atom is pushed.")
            st.button("Compute forces", icon=":material/arrow_outward:", disabled=not supported, on_click=queue, args=({"kind": "forces"},))
            if not supported:
                st.caption("Forces need a converged SCF.")
        else:
            forces = np.asarray(result["forces"])
            table = forces_table(forces, atoms.get_chemical_symbols())
            st.dataframe(table, hide_index=True, use_container_width=True)
            left, right = st.columns([3, 1], vertical_alignment="bottom")
            left.slider("Arrow scale in the 3D view", 0.2, 2.0, step=0.1, key="ds_arrow_scale", on_change=_store, args=("ds_arrow_scale",))
            if LOCAL and (result["path"] / "forces.csv").is_file():
                with right:
                    local_mode.file_buttons(result["path"] / "forces.csv", "forces_csv", columns=[st.container()])
            else:
                right.download_button("CSV", table.to_csv(index=False), "forces.csv", "text/csv", icon=":material/download:", use_container_width=True)
            if np.linalg.norm(forces, axis=1).max() * HA_PER_BOHR_TO_EV_PER_ANG >= MIN_FORCE_ARROW:
                st.caption("Each arrow starts at its atom and points along its force. All arrows share one display scale, so their relative lengths reflect force magnitudes. When every force is below 0.1 eV/Å (0.0019 Ha/Bohr), the arrows shrink with the forces; a force below 0.001 eV/Å (0.00002 Ha/Bohr) gets no arrow. F1, F2, … follow the atom order above. Adjusting the scale does not recalculate forces.")
            else:
                st.caption("All forces are effectively zero (below 0.001 eV/Å, or 0.00002 Ha/Bohr), so no arrows are drawn.")
            if result.get("forces_source") == "optimization":
                st.caption(f":material/route: From the last step of the geometry optimization, which calculated them at this structure. The largest "
                           f"is {np.linalg.norm(forces, axis=1).max() * HA_PER_BOHR_TO_EV_PER_ANG:.4f} eV/Å.")
            if settings["dispersion"]:
                st.caption("The forces include the D3 dispersion contribution.")
            with st.expander("How forces are calculated"):
                st.latex(r"\mathbf{F}_A = -\nabla_{\mathbf{R}_A} E_{\mathrm{tot}}, \qquad F_{A\alpha} = -\frac{\partial E_{\mathrm{tot}}}{\partial R_{A\alpha}},\quad \alpha\in\{x,y,z\}")
                st.markdown("The force on atom **A** is the negative derivative of the total energy with respect to its position **Rₐ**. It points toward decreasing energy. PyFock evaluates analytical derivatives from the saved, converged SCF result, including the basis-motion (Pulay) terms. Forces are reported in **Hartree/Bohr**.")

    with dipole_tab:
        if result is None:
            st.info(need_run)
        elif result["dipole"] is None:
            st.markdown("The dipole moment measures how the molecule's charge is separated, from the nuclei and the saved electron density.")
            st.button("Compute dipole moment", icon=":material/north_east:", on_click=queue, args=({"kind": "dipole"},))
        else:
            dipole = np.asarray(result["dipole"]) * AU_TO_DEBYE
            st.metric("Total dipole", f"{np.linalg.norm(dipole):.5f} Debye")
            st.dataframe(pd.DataFrame({"Component": ["X", "Y", "Z"], "Dipole (Debye)": dipole}), hide_index=True, use_container_width=True)
            if result["settings"].get("charge"):
                st.caption(":orange[The dipole moment of an ion depends on the origin of the coordinates; here it is that of the XYZ file.]")
            if np.linalg.norm(dipole) >= MIN_DIPOLE_ARROW:
                st.caption("In the 3D view the orange μ arrow starts at the centre of the atoms and points from negative toward positive charge; its length is scaled for visibility.")
            else:
                st.caption("The dipole is effectively zero (below 0.001 Debye), so it has no meaningful direction and no arrow is drawn.")
            with st.expander("How the dipole moment is calculated"):
                st.latex(r"\boldsymbol{\mu} = \sum_A Z_A\mathbf{R}_A - \int \mathbf{r}\,\rho(\mathbf{r})\,d^3r")
                st.latex(r"\mu_\alpha = \sum_A Z_A R_{A\alpha} - \sum_{ij} D_{ji}\langle\chi_i|r_\alpha|\chi_j\rangle, \qquad \alpha\in\{x,y,z\}")
                st.markdown("In atomic units, the dipole is the nuclear contribution minus the electronic contribution. **Zₐ** is the nuclear charge (the effective ionic charge when using an ECP), **Rₐ** is the nuclear position, and **ρ** is the electron number density. **D** is the saved density matrix and **χᵢ** are the atomic basis functions; PyFock evaluates their position integrals without rerunning SCF. Coordinates are measured from the XYZ origin, in Bohr.")
                st.latex(r"1\ e a_0 = 2.541746473\ \mathrm{Debye}, \qquad |\boldsymbol{\mu}|=\sqrt{\mu_x^2+\mu_y^2+\mu_z^2}")

    with data_tab:
        if result is None:
            st.info(need_run)
        elif LOCAL:
            folder = result["path"]
            st.markdown(f"**Run {result['run']['number']}** · every file of this calculation is in its run folder:")
            st.code(str(folder), language=None)
            if local_mode.client_is_local():
                st.button(f"Show run folder in {local_mode.file_manager_name()}", icon=":material/folder_open:",
                          key="lm_reveal_run", on_click=local_mode._file_action, args=(local_mode.reveal, str(folder)))
                st.caption("Structures and cube files open in the GUI's 3D viewer; scripts, logs and results open in this "
                           "computer's text editor, tables in its spreadsheet program.")
            else:
                st.caption("This browser is not on the computer that runs the GUI, so files open only in the GUI's own viewer.")
            local_mode.show_file_message()
            local_mode.file_list(folder, f"run{result['run']['number']}")
            with st.expander("Input script"):
                st.caption("Reproduces this calculation, including every property computed so far.")
                st.code(local_mode.read_text(folder / "input.py"), language="python")
            with st.expander("Calculation output"):
                st.code(strip_ansi(local_mode.read_text(folder / "output.txt", limit=local_mode.MAX_PREVIEW_CHARS)))
        else:
            from calculation_workflow import build_input_script
            python_script = build_input_script(result, use_gpu=gpu_wanted)
            folder, archive, archived = calculation_archive(result, opt, homo, lumo, python_script, gpu_wanted)
            extras = [name for name, present in (
                ("forces", "forces.csv" in archived),
                ("atomic charges", "atomic_charges.csv" in archived),
                ("localized orbitals", any(n.startswith("localized_orbitals/") for n in archived)),
                (f"{sum(n.startswith('cubes/') for n in archived)} cube files", any(n.startswith("cubes/") for n in archived)),
                ("the geometry optimization", any(n.startswith("optimization/") for n in archived))) if present]
            st.download_button("Download everything (ZIP)", archive, f"{folder}.zip", "application/zip", type="primary",
                               icon=":material/folder_zip:", use_container_width=True,
                               help="One folder with every file below, a README listing them, and anything else computed so far: "
                                    "forces, charges, localized orbitals, cube files and the geometry optimization that led to this structure.")
            st.caption("input.py · output.txt · structure.xyz · results.json · density matrix · orbital energies"
                       + (" · atomic populations" if polarized else "")
                       + (f" · {' · '.join(extras)}" if extras else "") + " · README.txt")
            files = st.columns(2)
            files[0].download_button("Input script", python_script, "pyfock_calculation.py", "text/x-python", icon=":material/download:", use_container_width=True)
            files[1].download_button("Output log", strip_ansi(result["log"]), "pyfock_output.txt", "text/plain", icon=":material/download:", use_container_width=True)
            more = st.columns(2)
            more[0].download_button("Density matrix, α + β (CSV)" if polarized else "Density matrix (CSV)", pd.DataFrame(result["dmat"]).to_csv(index=False), "density_matrix.csv", "text/csv",
                                    icon=":material/download:", use_container_width=True)
            more[1].download_button("Structure (XYZ)", result["settings"]["xyz_content"], "molecule.xyz", "chemical/x-xyz",
                                    icon=":material/download:", use_container_width=True)
            st.download_button("All results (JSON)", results_json(result, homo, lumo), "pyfock_results.json", "application/json",
                               icon=":material/download:", use_container_width=True)
            with st.expander("Input script"):
                st.caption("Reproduces this calculation, including every property computed so far"
                           + (", written for the GPU (`use_gpu=True`)." if gpu_wanted else "."))
                if gpu_wanted and not result.get("ran_on_gpu"):
                    st.caption(f":material/memory: The calculation in this app ran on the CPU ({cpu_reason(result['settings']) or 'the GPU could not be used'})"
                               + ("." if polarized else "; the script runs on a GPU where CuPy finds one."))
                st.code(python_script, language="python")
            with st.expander("Calculation output"):
                st.code(strip_ansi(result["log"]))
            with st.expander("Density matrix (α + β)" if polarized else "Density matrix"):
                st.dataframe(pd.DataFrame(result["dmat"]), use_container_width=True)

    with history_tab:
        history = st.session_state.get("ds_history", [])
        if LOCAL:
            frame = local_mode.runs_table(runs, HARTREE_IN["kcal/mol"])
            if frame.empty:
                st.info(f"Every calculation in **{project.name}** is saved as a numbered run and listed here, also after "
                        "the GUI is closed and opened again.")
            else:
                st.session_state.lm_runs_order = [r["path"] for r in runs]
                st.dataframe(frame, hide_index=True, use_container_width=True, key="lm_runs_table", on_select=load_selected_run,
                             selection_mode="single-row",
                             column_config={"Energy (Ha)": st.column_config.NumberColumn(format="%.8f")})
                st.caption("Select a run to show it: its structure and settings become the page's. Compare energies only "
                           "between runs on the same molecule; different basis sets and functionals give different absolute energies.")
                if local_mode.client_is_local():
                    row = st.columns(2)
                    row[0].button("Open as a spreadsheet", icon=":material/table:", key="lm_history_csv", use_container_width=True,
                                  on_click=open_history_spreadsheet, args=(frame,),
                                  help="Writes history.csv into the project folder and opens it.")
                    row[1].button(f"Show project in {local_mode.file_manager_name()}", icon=":material/folder_open:",
                                  key="lm_reveal_project_history", use_container_width=True, on_click=local_mode._file_action, args=(local_mode.reveal, str(project.path)))
                local_mode.show_file_message()
        elif not history:
            st.info("Each run you do in this session is listed here, so you can compare functionals, basis sets and settings.")
        else:
            frame = pd.DataFrame(history)
            frame["ΔE vs lowest (kcal/mol)"] = (frame["Energy (Ha)"] - frame["Energy (Ha)"].min()) * HARTREE_IN["kcal/mol"]
            st.dataframe(frame, hide_index=True, use_container_width=True)
            st.caption("Compare energies only between runs on the same molecule. Different basis sets and functionals give different absolute energies; the trends are what matter.")
            row = st.columns(2)
            row[0].download_button("History (CSV)", frame.to_csv(index=False), "pyfock_runs.csv", "text/csv", icon=":material/download:", use_container_width=True)
            row[1].button("Clear history", icon=":material/delete:", use_container_width=True,
                          on_click=lambda: st.session_state.update(ds_history=[]))

    with learn_tab:
        family, rung, about = FUNCTIONAL_INFO[xc_now]
        st.markdown("#### The self-consistent field (SCF) cycle")
        st.markdown(
            "1. **Initial guess** — a starting electron density: SANO adds up atomic densities; Core diagonalizes the one-electron Hamiltonian.\n"
            "2. **Build the Kohn–Sham matrix** from that density: kinetic and nuclear terms, the Coulomb repulsion **J** (accelerated by density fitting with the auxiliary basis, unless that is switched off), and the exchange–correlation potential integrated on a numerical grid (plus exact exchange for HF and hybrids).\n"
            "3. **Solve** the matrix eigenvalue problem for new orbitals and orbital energies.\n"
            "4. **Rebuild the density** from the occupied orbitals, extrapolate with DIIS, and repeat until the energy change falls below the convergence criterion."
        )
        st.latex(r"\left[-\tfrac12\nabla^2 + v_{\mathrm{ext}} + v_{\mathrm H}[\rho] + v_{\mathrm{xc}}[\rho]\right]\phi_i = \varepsilon_i\,\phi_i")
        st.latex(r"\rho(\mathbf r) = 2\sum_{i}^{\mathrm{occ}} |\phi_i(\mathbf r)|^2")
        st.latex(r"\mathbf F\,\mathbf C = \mathbf S\,\mathbf C\,\boldsymbol\varepsilon, \qquad E = T_s + E_{\mathrm{ne}} + J + E_{\mathrm{xc}} + E_{\mathrm{nn}}")
        st.caption("In a basis of atomic orbitals χ, each orbital is φᵢ = Σ C_μi χ_μ; F is the Kohn–Sham (Fock) matrix and S the overlap matrix.")
        st.markdown("#### Open shells: radicals, triplets and ions")
        st.markdown("A closed shell puts one α and one β electron into every orbital. With unpaired electrons, the two spins feel different "
                    "exchange potentials, so each gets orbitals of its own (spin-polarized or unrestricted Kohn–Sham, UKS; for HF, UHF), "
                    "and the functional depends on both spin densities:")
        st.latex(r"\left[-\tfrac12\nabla^2 + v_{\mathrm{ext}} + v_{\mathrm H}[\rho] + v_{\mathrm{xc}}^{\sigma}[\rho_\alpha,\rho_\beta]\right]\phi_i^\sigma = \varepsilon_i^\sigma\,\phi_i^\sigma")
        st.latex(r"\rho_\sigma(\mathbf r) = \sum_i^{N_\sigma} |\phi_i^\sigma(\mathbf r)|^2, \qquad \sigma\in\{\alpha,\beta\}")
        st.markdown("- The **multiplicity** is $2S+1 = N_\\alpha - N_\\beta + 1$: a radical with one unpaired electron is a doublet, O₂ in its ground state a triplet.\n"
                    "- The **spin density** $\\rho_\\alpha - \\rho_\\beta$ shows where the unpaired electrons are; it can be negative, as at the middle carbon of the allyl radical.\n"
                    "- **⟨S²⟩** is S(S+1) for a pure spin state; a larger value (spin contamination) means that states of higher spin are mixed in.\n"
                    "- A **broken-symmetry singlet** has α and β electrons in different places, as in a stretched H₂, which a closed shell describes badly.\n"
                    "- When the multiplicity is not known, compare the energies of the possible ones, or let the SCF find it.")
        st.caption("Examples: Oxygen (triplet), Methyl radical, Allyl radical, Water cation, Chromium oxide (its multiplicity is found by the SCF) and "
                   "Stretched hydrogen (broken symmetry).")
        st.markdown("#### Atomic charges")
        st.markdown("The electron density belongs to the whole molecule; a charge per atom needs a rule that divides it. **Mulliken** and **Löwdin** "
                    "divide it by basis functions, which is fast but depends on the basis set. **Bader** (QTAIM) divides space at the surfaces where "
                    "the density between the atoms is lowest, so only the density itself matters:")
        st.latex(r"q_A = Z_A - \int_{\Omega_A}\rho(\mathbf r)\,d^3r, \qquad \nabla\rho\cdot\mathbf n = 0 \ \text{on the surface of } \Omega_A")
        st.caption("Try Water, Formic Acid or AgCl, and compare the three methods under **Charges**.")
        st.markdown("#### Bonds and lone pairs: localized orbitals")
        st.markdown("The occupied orbitals can be mixed by any orthogonal matrix **U** without changing the density or the energy. Localization picks "
                    "the mixture whose orbitals are as compact as possible, and these look like the lines and dots of a Lewis structure:")
        st.latex(r"\tilde\phi_i(\mathbf r) = \sum_{j}^{\mathrm{occ}} \phi_j(\mathbf r)\,U_{ji}, \qquad \mathbf U^{\mathsf T}\mathbf U = \mathbf 1")
        st.caption("Try Water (two bonds, two lone pairs), Acetone (the C=O double bond with Pipek–Mezey and with Boys) or Benzene (delocalized π electrons) "
                   "under **Bonds & lone pairs**.")
        st.markdown("#### Jacob's ladder of functionals")
        ladder = [("LDA", "density ρ"), ("GGA", "ρ and its gradient ∇ρ"), ("meta-GGA", "ρ, ∇ρ and kinetic energy density τ"),
                  ("Hybrid", "… plus a share of exact exchange"), ("Double hybrid, RPA", "… plus virtual orbitals")]
        st.markdown("| Rung | Depends on | In this app |\n|---|---|---|\n" + "\n".join(
            f"| {step} · {name} | {depends} | {', '.join(k for k in functional_choices if FUNCTIONAL_INFO[k][1] == step) or '—'} |"
            for step, (name, depends) in enumerate(ladder, 1)))
        rung_text = "is not on the ladder (no correlation)" if rung == 0 else f"is on rung {rung} ({family})"
        st.caption(f"Your choice, **{xc_now}**, {rung_text}. {about} Higher rungs are usually more accurate and more expensive.")
        st.markdown("#### Range-separated hybrids")
        st.markdown("These hybrids split the electron repulsion into a short- and a long-range part and use a different share of exact "
                    "exchange in each. Most, such as CAM-B3LYP and the ωB97 family, use more at long range, which corrects "
                    "charge-transfer states and frontier orbital energies; the screened hybrid HSE06 uses it at short range only.")
        st.latex(r"\frac{1}{r} = \frac{1-\mathrm{erf}(\omega r)}{r} + \frac{\mathrm{erf}(\omega r)}{r}")
        st.markdown("#### Nonlocal correlation (VV10)")
        st.markdown("VV10 and its revision rVV10 describe London dispersion from the density itself, by letting every pair of points "
                    "interact through a kernel Φ that depends on the density and its gradient at both:")
        st.latex(r"E_c^{\mathrm{nl}} = \int \rho(\mathbf r)\left[\beta + \tfrac12\int \rho(\mathbf r')\,\Phi(\mathbf r,\mathbf r')\,d^3r'\right]d^3r")
        st.caption("PyFock includes it in the SCF and in the forces. It is listed as its own term among the energy components.")
        st.markdown("#### Density fitting (RI)")
        st.markdown("The Coulomb term needs integrals over four basis functions, whose number grows with the fourth power of the basis size. "
                    "Density fitting (resolution of the identity) expands products of basis functions in an auxiliary basis (P, Q), so that "
                    "integrals over three and two functions are enough:")
        st.latex(r"(\mu\nu|\lambda\sigma) \approx \sum_{PQ} (\mu\nu|P)\,(P|Q)^{-1}\,(Q|\lambda\sigma)")
        st.caption("Exact exchange can be fitted in the same way. Switch density fitting off under Advanced to use the four-center integrals themselves.")
        st.markdown("#### Basis sets")
        st.dataframe(pd.DataFrame({"Basis set": list(BASIS_INFO), "What it is": list(BASIS_INFO.values())}), hide_index=True, use_container_width=True)
        st.caption("SAO uses spherical (pure) d and f functions (5 and 7 per shell); CAO uses Cartesian ones (6 and 10). The extra Cartesian functions slightly change energies.")
        st.markdown("#### Dispersion correction (D3)")
        st.markdown("Semilocal functionals miss the long-range attraction between fluctuating charge distributions (London dispersion). "
                    "Grimme's D3 adds it as a sum over atom pairs, with coefficients that depend on each atom's coordination and a damping "
                    "function that switches the term off at short range, where the functional already describes the interaction:")
        st.latex(r"E_{\mathrm{disp}} = -\sum_{A<B}\sum_{n=6,8} s_n\,\frac{C_n^{AB}}{R_{AB}^{\,n}}\,f_{\mathrm{damp},n}(R_{AB})")
        st.caption("It depends only on the geometry, so PyFock adds it after the SCF (and its gradient to the forces); it never changes the orbitals.")
        st.markdown("#### Geometry optimization")
        st.markdown("The equilibrium structure is where every force vanishes, a minimum of the energy surface E(R). Each cycle computes the "
                    "energy and the forces with PyFock; the optimizer then moves the atoms downhill. Quasi-Newton methods such as (L)BFGS "
                    "also learn the curvature (the Hessian) from the forces of earlier steps, so they take well-sized steps:")
        st.latex(r"\mathbf R_{k+1} = \mathbf R_k + \alpha_k\,\mathbf H_k^{-1}\,\mathbf F_k, \qquad \text{converged when } \max_A |\mathbf F_A| < f_{\max}")
        st.caption("A converged optimization finds the nearest minimum, not necessarily the lowest one; a symmetric start can also end on a saddle point.")
        st.markdown("#### Units")
        st.markdown("1 Hartree = 27.2114 eV = 627.51 kcal/mol = 2625.5 kJ/mol · 1 Bohr = 0.529177 Å · 1 e·a₀ = 2.5417 Debye · "
                    "forces in Hartree/Bohr (1 Ha/Bohr = 51.42 eV/Å); the optimizer works in eV and Å, as ASE does.")

st.divider()
st.caption(f"PyFock GUI · DFT using PyFock · PyFock {__import__('pyfock').__version__} · [Website]({WEBSITE_URL}) · [Documentation]({DOCS_URL})")
if LOCAL:
    local_mode.save_page_state(project)  # reopening the project brings back this structure and these settings
