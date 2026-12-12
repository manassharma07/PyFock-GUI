"""DFT Studio: the Home page's DFT workflow redesigned around one interactive 3D view.

The classic Home page is unchanged. This page offers everything it does (molecule input,
all SCF settings, energies, orbitals, convergence, forces, dipole, PySCF comparison, cube
files, scripts and logs) and adds: .xyz upload, computing properties in the same run, energy
units, a clickable orbital-level diagram, a run history for comparisons, a results JSON
download and a Learn tab. Forces, the dipole and orbital or density surfaces all appear in
the same viewer, which has its own controls (style, labels, layers, isovalue, opacity, PNG).
"""
import numba_kernel_cache  # noqa: F401  (must run before numba/pyfock are imported)

import contextlib
import io
import json
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ase.io import read as ase_read

import mol_viewer
from dft_options import (
    BASIS_INFO, BASIS_SETS, EXAMPLE_MOLECULE_CHOICES, EXAMPLE_MOLECULES, FUNCTIONAL_INFO,
    PYSCF_XC_FUNCTIONALS, XC_FUNCTIONALS,
)
from gui_common import render_sidebar

st.set_page_config(
    page_title="DFT Studio · PyFock GUI",
    page_icon="⚛️",
    layout="wide",
    menu_items={"About": "PyFock GUI - A web interface for PyFock, a pure Python DFT code with Numba JIT acceleration"},
)
render_sidebar()

HARTREE_IN = {"Ha": 1.0, "eV": 27.211386245988, "kcal/mol": 627.5094740631, "kJ/mol": 2625.4996394799}
HA_TO_EV = HARTREE_IN["eV"]
AU_TO_DEBYE = 2.541746473
VIEWER_HEIGHT = 500
MAX_VIEWER_SURFACES = 6
NCORES = 1  # the hosted app runs on a small shared machine
DEFAULTS = {
    "ds_molecule": "Water", "ds_xyz_custom": "", "ds_xc": "LDA", "ds_basis": "sto-3g", "ds_ao": "SAO",
    "ds_aux": "def2-universal-jfit", "ds_grid": 3, "ds_guess": "sano", "ds_conv": 1e-6, "ds_maxit": 20,
    "ds_also": [], "ds_res": 40, "ds_arrow_scale": 1.0, "ds_unit": "Ha", "ds_orbital": None,
}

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
        div[data-testid="stColumn"]:has(#ds-viewer-column) iframe { height: 400px !important; }
        /* Metric cards two per row instead of one per row. */
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[data-testid="stMetric"]) { flex-direction: row; flex-wrap: wrap; gap: 0.6rem; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[data-testid="stMetric"]) > div[data-testid="stColumn"] {
          min-width: calc(50% - 0.6rem) !important; width: calc(50% - 0.6rem) !important; flex: 1 1 calc(50% - 0.6rem) !important; }
        div[data-testid="stMetricValue"] { font-size: 1.1rem; }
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


for _key, _default in DEFAULTS.items():
    _keep(_key, _default)
if st.session_state.ds_molecule not in EXAMPLE_MOLECULE_CHOICES:
    st.session_state.ds_molecule = DEFAULTS["ds_molecule"]
XYZ_KEY = "ds_xyz_custom" if st.session_state.ds_molecule == "Custom" else f"ds_xyz_{st.session_state.ds_molecule}"
if XYZ_KEY != "ds_xyz_custom":
    _keep(XYZ_KEY, EXAMPLE_MOLECULES[st.session_state.ds_molecule])


# ---------------------------------------------------------------- helpers
def parse_atoms(xyz_text):
    if not xyz_text.strip():
        return None, "Paste or upload XYZ coordinates to begin."
    try:
        return ase_read(StringIO(xyz_text.strip() + "\n"), format="xyz"), None
    except Exception as exc:
        return None, f"Could not read the XYZ coordinates: {exc}"


def frontier(dft):
    occupied = np.where(dft.mo_occupations > 1e-8)[0]
    if 0 < len(occupied) < len(dft.mo_energies):
        return int(occupied[-1]), int(occupied[-1]) + 1
    return None, None


def orbital_tag(index, homo, lumo):
    if homo is None:
        return ""
    if index == homo:
        return "HOMO"
    if index == lumo:
        return "LUMO"
    return f"HOMO−{homo - index}" if index < homo else f"LUMO+{index - lumo}"


def surface_name(key, homo, lumo):
    index, resolution = key
    if index is None:
        return f"Electron density · {resolution}³"
    tag = orbital_tag(index, homo, lumo)
    return f"MO {index}{' · ' + tag if tag else ''} · {resolution}³"


def forces_supported(dft):
    return dft.converged and dft.xc != "HF" and getattr(dft, "exx_coef", 0.0) == 0 and dft.isDF


def energy_text(value_ha, unit, digits=8):
    return f"{value_ha * HARTREE_IN[unit]:.{digits if unit == 'Ha' else max(digits - 3, 3)}f} {unit}"


def strip_ansi(text):
    import re
    return re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])").sub("", text)


def queue(*tasks):
    st.session_state.setdefault("ds_pending", []).extend(tasks)


def queue_run():
    tasks = [{"kind": "run"}]
    also = st.session_state.get("ds_also") or []
    if "Forces" in also:
        tasks.append({"kind": "forces", "auto": True})
    if "Dipole" in also:
        tasks.append({"kind": "dipole"})
    if "HOMO & LUMO" in also:
        tasks.append({"kind": "homo_lumo"})
    if "Density" in also:
        tasks.append({"kind": "cube", "orbital": None})
    if "PySCF check" in also:
        tasks.append({"kind": "comparison"})
    queue(*tasks)


def load_upload():
    upload = st.session_state.get("ds_upload")
    if upload is not None:
        st.session_state.ds_xyz_custom = upload.getvalue().decode("utf-8", errors="replace")
        st.session_state.ds_molecule = "Custom"
        _store("ds_xyz_custom")
        _store("ds_molecule")


def pick_orbital_from_plot():
    def field(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    points = field(field(st.session_state.get("ds_mo_plot") or {}, "selection") or {}, "points") or []
    if points:
        data = field(points[0], "customdata")
        if data is None:
            data = field(points[0], "point_index")
        index = data[0] if isinstance(data, (list, tuple)) else data
        if index is not None:
            st.session_state.ds_orbital = int(index)
            _store("ds_orbital")


def note_in_history(result, column, value):
    history = st.session_state.get("ds_history", [])
    row = result.get("history_row")
    if row is not None and row < len(history):
        history[row][column] = value


def focus_surface(key):
    result = st.session_state.get("ds_result")
    if result is not None:
        result["focus"] = list(key)


# ---------------------------------------------------------------- current settings
molecule_xyz = st.session_state[XYZ_KEY]
atoms, atoms_error = parse_atoms(molecule_xyz)
settings = dict(
    xyz_content=molecule_xyz, basis_set=st.session_state.ds_basis, auxbasis=st.session_state.ds_aux,
    xc_functional=st.session_state.ds_xc, grid_level=int(st.session_state.ds_grid),
    initial_guess=st.session_state.ds_guess, conv_crit=float(st.session_state.ds_conv),
    max_iterations=int(st.session_state.ds_maxit), ncores=NCORES, use_sao_basis=st.session_state.ds_ao == "SAO",
)
results_cleared = False
if st.session_state.get("ds_result") is not None and st.session_state.ds_result["settings"] != settings:
    st.session_state.pop("ds_result")
    results_cleared = True
if st.session_state.get("ds_error") is not None and st.session_state.ds_error[2] != settings:
    st.session_state.pop("ds_error")


# ---------------------------------------------------------------- work queue
def run_scf_task(area):
    from calculation_workflow import run_scf
    log = io.StringIO()
    with area:
        with st.status("Running the SCF calculation…", expanded=False) as status:
            try:
                if atoms is None:
                    raise ValueError(atoms_error)
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    completed = run_scf(settings)
            except Exception as exc:
                st.session_state.ds_error = (str(exc), log.getvalue(), dict(settings))
                st.session_state.pop("ds_result", None)
                status.update(label="The SCF calculation failed", state="error")
                return False
            completed["log"] = log.getvalue()
            completed["focus"] = None
            completed["cube_order"] = []
            dft = completed["dft"]
            homo, lumo = frontier(dft)
            history = st.session_state.setdefault("ds_history", [])
            history.append({
                "Run": len(history) + 1,
                "Molecule": atoms.get_chemical_formula(),
                "Functional": settings["xc_functional"],
                "Basis": settings["basis_set"],
                "AO": "SAO" if settings["use_sao_basis"] else "CAO",
                "Grid": "–" if settings["xc_functional"] == "HF" else settings["grid_level"],
                "Energy (Ha)": float(completed["energy"]),
                "Gap (eV)": None if homo is None else float((dft.mo_energies[lumo] - dft.mo_energies[homo]) * HA_TO_EV),
                "Iterations": int(dft.niter),
                "Converged": bool(dft.converged),
                "Time (s)": round(float(completed["elapsed"]), 2),
                "|μ| (D)": None,
                "max |F| (Ha/Bohr)": None,
            })
            completed["history_row"] = len(history) - 1
            st.session_state.ds_result = completed
            st.session_state.pop("ds_error", None)
            verdict = "converged" if dft.converged else "did not converge"
            status.update(label=f"SCF {verdict} in {dft.niter} iterations · {completed['elapsed']:.1f} s",
                          state="complete" if dft.converged else "error")
    return True


def property_task(task, area):
    from calculation_workflow import calculate_dipole, calculate_forces, compare_energy, generate_cube
    result = st.session_state.get("ds_result")
    if result is None:
        return
    dft, kind = result["dft"], task["kind"]
    homo, lumo = frontier(dft)
    if kind == "homo_lumo":
        if homo is None:
            area.info("This system has no HOMO/LUMO pair to plot.")
            return
        for index in (homo, lumo):
            property_task({"kind": "cube", "orbital": index}, area)
        return
    if kind == "forces" and not forces_supported(dft):
        area.info("Forces were skipped: analytical forces need converged, density-fitted, pure DFT (not HF or hybrids).")
        return
    if kind == "cube":
        resolution = int(st.session_state.ds_res)
        key = (task["orbital"], resolution)
        if key in result["cubes"]:
            result["cube_order"] = [k for k in result["cube_order"] if k != key] + [key]
            result["focus"] = list(key)
            return
        label = "Generating the electron density" if task["orbital"] is None else f"Generating MO {task['orbital']}"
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
    elif kind == "comparison":
        if result["comparison"] is not None:
            return
        label = "Running the PySCF reference calculation"
        action = {"kind": "comparison", "xc": PYSCF_XC_FUNCTIONALS.get(result["settings"]["xc_functional"], "HF")}
        compute = lambda: compare_energy(result, PYSCF_XC_FUNCTIONALS)  # noqa: E731

        def save(value):
            result["comparison"] = value
    else:
        return
    log = io.StringIO()
    with area:
        with st.spinner(label + "…"):
            try:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    value = compute()
                save(value)
                if action not in result["actions"]:
                    result["actions"].append(action)
            except Exception as exc:
                st.error(f"{label} failed: {exc}")
            finally:
                result["log"] += f"\n--- {label} ---\n" + log.getvalue()


# ---------------------------------------------------------------- page
title_col, guide_col = st.columns([5, 1], vertical_alignment="bottom")
with title_col:
    st.title("⚛️ DFT Studio")
    st.caption("Set up a Kohn–Sham DFT calculation with PyFock, run it, and explore every result next to one interactive 3D view.")
with guide_col:
    with st.popover("Guide", icon=":material/school:", use_container_width=True):
        st.markdown(
            "**1 · Molecule** — pick an example, edit its coordinates, or upload an `.xyz` file.  \n"
            "**2 · Method** — choose a functional and a basis set; ⚙ holds the finer settings.  \n"
            "**3 · Run** — optionally tick properties to compute in the same run.  \n"
            "**4 · Explore** — results are in the tabs; forces, the dipole and orbitals appear in the 3D view, "
            "whose buttons switch layers, surfaces and styles.  \n\n"
            "Hover over any ⓘ for an explanation, and open **Learn** for the theory behind each step."
        )

view_col, work_col = st.columns([1.05, 1], gap="large")
with view_col:
    st.markdown('<span id="ds-viewer-column"></span>', unsafe_allow_html=True)
    status_area = st.container()

pending = st.session_state.pop("ds_pending", [])
for task in pending:
    if task["kind"] == "run":
        if not run_scf_task(status_area):
            break
    else:
        property_task(task, status_area)

result = st.session_state.get("ds_result")
dft = result["dft"] if result else None
homo, lumo = frontier(dft) if dft is not None else (None, None)

# ---------------------------------------------------------------- 3D view
with view_col:
    if atoms is None:
        st.info(atoms_error)
    else:
        layers, surfaces, active = [], [], -1
        if result is not None and result["forces"] is not None:
            forces = np.asarray(result["forces"])
            norms = np.linalg.norm(forces, axis=1)
            largest = float(norms.max()) if len(norms) else 0.0
            arrows, labels = [], []
            if largest > 1e-10:
                size = max(float(np.ptp(atoms.positions, axis=0).max()), 1.0)
                scale = 0.65 * size * float(st.session_state.ds_arrow_scale) / largest
                for index, (position, force, norm) in enumerate(zip(atoms.positions, forces, norms)):
                    if norm > 1e-10:
                        end = position + force * scale
                        arrows.append({"start": position, "end": end, "radius": 0.06})
                        labels.append({"pos": end + force / norm * 0.35, "text": f"F{index + 1}", "size": 15})
            layers.append({"id": "forces", "label": "Forces", "arrows": arrows, "labels": labels})
        if result is not None and result["dipole"] is not None:
            dipole = np.asarray(result["dipole"]) * AU_TO_DEBYE
            magnitude = float(np.linalg.norm(dipole))
            arrows, labels = [], []
            if magnitude > 1e-10:
                center = atoms.positions.mean(axis=0)
                vector = dipole / magnitude * max(float(np.ptp(atoms.positions, axis=0).max()), 1.0)
                arrows.append({"start": center, "end": center + vector, "radius": 0.08, "color": "#f2a541"})
                labels.append({"pos": center + vector * (1 + 0.45 / np.linalg.norm(vector)), "text": "μ", "size": 22, "color": "#f2a541"})
            layers.append({"id": "dipole", "label": "Dipole", "arrows": arrows, "labels": labels})
        if result is not None and result["cube_order"]:
            shown = result["cube_order"][-MAX_VIEWER_SURFACES:]
            surfaces = [{"name": surface_name(k, homo, lumo), "cube_text": result["cubes"][k], "signed": k[0] is not None} for k in shown]
            focus = tuple(result["focus"]) if result.get("focus") else None
            active = shown.index(focus) if focus in shown else -1
        try:
            html = mol_viewer.scene_html(
                atoms, layers=layers, surfaces=surfaces, active_surface=active, toolbar=True,
                focus=None if result is None else json.dumps(result.get("focus")),
                name=f"{atoms.get_chemical_formula()}-{settings['xc_functional']}-{settings['basis_set']}",
            )
            mol_viewer.show(html, height=VIEWER_HEIGHT)
        except Exception as exc:
            st.warning(f"The 3D view could not be drawn: {exc}")
        if result is not None:
            verdict = "converged" if dft.converged else "not converged"
            st.caption(
                f"**{atoms.get_chemical_formula()}** · {settings['xc_functional']}/{settings['basis_set']} · "
                f"E = {result['energy']:.8f} Ha · {verdict} in {dft.niter} iterations · {result['elapsed']:.2f} s · "
                f"{result['basis'].bfs_nao} basis functions"
            )
        else:
            electrons = int(atoms.get_atomic_numbers().sum())
            st.caption(f"**{atoms.get_chemical_formula()}** · {len(atoms)} atoms · {electrons} electrons · "
                       "drag to rotate; the buttons on the view switch style, labels and (after a run) forces, dipole and orbitals.")
    if results_cleared:
        st.caption(":material/info: Settings changed, so the previous results were cleared. Press **Run SCF** to update them.")
    if st.session_state.get("ds_error") is not None:
        message, error_log, _ = st.session_state.ds_error
        st.error(f"Calculation failed: {message}")
        with st.expander("Output of the failed calculation"):
            st.code(strip_ansi(error_log))

# ---------------------------------------------------------------- setup
with work_col:
    with st.container(border=True):
        st.markdown("##### 1 · Molecule")
        pick, edit, upload = st.columns([6, 1, 1], vertical_alignment="bottom")
        pick.selectbox("Molecule", EXAMPLE_MOLECULE_CHOICES, key="ds_molecule", on_change=_store, args=("ds_molecule",),
                       label_visibility="collapsed", help="Example molecules; choose Custom to paste your own.")
        with edit.popover("", icon=":material/edit:", help="Edit the XYZ coordinates", use_container_width=True):
            st.text_area("XYZ coordinates", key=XYZ_KEY, height=220, on_change=_store, args=(XYZ_KEY,),
                         placeholder="3\nWater\nO 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0",
                         help="Line 1: number of atoms. Line 2: a title. Then one line per atom: element and x, y, z in Å.")
        with upload.popover("", icon=":material/upload_file:", help="Upload an .xyz file", use_container_width=True):
            st.file_uploader("Upload an .xyz file", type=["xyz"], key="ds_upload", on_change=load_upload)
        if st.session_state.ds_molecule == "Custom" and not molecule_xyz.strip():
            st.caption("Paste coordinates with the ✏️ button or upload a file with ⬆.")
        elif atoms is not None:
            st.caption(f"{atoms.get_chemical_formula()} · {len(atoms)} atoms · elements: {', '.join(sorted(set(atoms.get_chemical_symbols())))}")
        else:
            st.caption(f":red[{atoms_error}]")

        st.markdown("##### 2 · Method")
        method_left, method_right = st.columns(2)
        method_left.selectbox(
            "Functional", list(XC_FUNCTIONALS), key="ds_xc", on_change=_store, args=("ds_xc",),
            format_func=lambda k: k if FUNCTIONAL_INFO[k][0] == k else f"{k} · {FUNCTIONAL_INFO[k][0]}",
            help="The exchange–correlation approximation. Families climb Jacob's ladder: LDA → GGA → meta-GGA → hybrid. See Learn.",
        )
        method_right.selectbox(
            "Basis set", BASIS_SETS, key="ds_basis", on_change=_store, args=("ds_basis",),
            help="Gaussian functions that build the orbitals. Larger sets are more accurate and slower. The hosted app allows up to 120 basis functions.",
        )
        st.caption(f"{FUNCTIONAL_INFO[st.session_state.ds_xc][2]} **Basis:** {BASIS_INFO[st.session_state.ds_basis]}")
        ao_col, adv_col = st.columns([1, 1], vertical_alignment="bottom")
        ao_col.radio(
            "Atomic orbitals", ["SAO", "CAO"], key="ds_ao", on_change=_store, args=("ds_ao",), horizontal=True,
            help="SAO: spherical (pure) functions — 5 d and 7 f components. CAO: Cartesian — 6 d and 10 f components.",
        )
        is_hf = st.session_state.ds_xc == "HF"
        with adv_col.popover("Advanced", icon=":material/tune:", use_container_width=True):
            st.text_input("Auxiliary basis", key="ds_aux", on_change=_store, args=("ds_aux",),
                          help="Density fitting expands the electron density in this basis to speed up the Coulomb term.")
            st.slider("Integration grid level", 0, 5, key="ds_grid", on_change=_store, args=("ds_grid",), disabled=is_hf,
                      help="Accuracy of the numerical grid for the XC energy: 0 is coarsest, 5 finest. Not used for HF.")
            st.radio("Initial guess", ["sano", "core"], key="ds_guess", on_change=_store, args=("ds_guess",), horizontal=True,
                                 format_func=lambda v: "SANO" if v == "sano" else "Core",
                                 help="SANO: superposition of atomic natural orbitals. Core: diagonalize the core Hamiltonian.")
            st.number_input("Convergence criterion (Ha)", min_value=1e-8, max_value=1e-3, key="ds_conv", format="%.1e",
                            on_change=_store, args=("ds_conv",), help="SCF stops when the energy changes by less than this between iterations.")
            st.number_input("Max iterations", min_value=1, max_value=50, key="ds_maxit", on_change=_store, args=("ds_maxit",))
        grid_text = "no grid (HF)" if is_hf else f"grid {st.session_state.ds_grid}"
        st.caption(f"⚙ {st.session_state.ds_aux} · {grid_text} · {'SANO' if st.session_state.ds_guess == 'sano' else 'Core'} guess · "
                   f"ΔE < {float(st.session_state.ds_conv):.0e} Ha · ≤ {st.session_state.ds_maxit} iterations")

        st.markdown("##### 3 · Run")
        st.pills("Also compute after the SCF", ["Forces", "Dipole", "HOMO & LUMO", "Density", "PySCF check"],
                 selection_mode="multi", key="ds_also", on_change=_store, args=("ds_also",),
                 help="Selected properties are computed right after the SCF. You can also add them later from the tabs.")
        st.button("Run SCF", icon=":material/play_arrow:", type="primary", use_container_width=True,
                  disabled=atoms is None, on_click=queue_run)

    # ------------------------------------------------------------ results
    tabs = st.tabs([":material/insights: Summary", ":material/stacked_line_chart: Orbitals", ":material/trending_down: Convergence",
                    ":material/arrow_outward: Forces", ":material/north_east: Dipole", ":material/balance: Benchmark",
                    ":material/description: Data", ":material/history: History", ":material/school: Learn"])
    need_run = "Run the SCF to see this. Everything here uses the saved result, so changing plots never repeats the SCF."

    with tabs[0]:  # Summary
        if result is None:
            st.info(need_run)
        else:
            if dft.converged:
                st.success(f"SCF converged in {dft.niter} iterations ({result['elapsed']:.2f} s).", icon=":material/check_circle:")
            else:
                st.warning(f"SCF did not converge in {dft.niter} iterations. Properties from this density may be inaccurate; forces require convergence.")
            st.radio("Energy unit", list(HARTREE_IN), key="ds_unit", on_change=_store, args=("ds_unit",), horizontal=True)
            unit = st.session_state.ds_unit
            first = st.columns(2)
            first[0].metric("Total energy", energy_text(result["energy"], unit))
            gap = None if homo is None else (dft.mo_energies[lumo] - dft.mo_energies[homo]) * HA_TO_EV
            first[1].metric("HOMO–LUMO gap", "N/A" if gap is None else f"{gap:.4f} eV")
            second = st.columns(3)
            second[0].metric("SCF iterations", f"{dft.niter}")
            second[1].metric("Wall time", f"{result['elapsed']:.2f} s")
            second[2].metric("Basis functions", f"{result['basis'].bfs_nao}")
            extra = []
            if result["dipole"] is not None:
                extra.append(("Dipole |μ|", f"{np.linalg.norm(result['dipole']) * AU_TO_DEBYE:.4f} D"))
            if result["forces"] is not None:
                extra.append(("Largest |F|", f"{np.linalg.norm(result['forces'], axis=1).max():.2e} Ha/Bohr"))
            if result["comparison"] is not None:
                extra.append(("PySCF |ΔE|", f"{abs(result['comparison']['energy'] - result['energy']) * 1000:.6f} mHa"))
            if extra:
                for column, (label, value) in zip(st.columns(len(extra)), extra):
                    column.metric(label, value)
            components = [
                ("Kinetic", dft.Kinetic_energy), ("Nuclear–electron", dft.Nuc_energy), ("Coulomb (J)", dft.J_energy),
                ("Exchange–correlation", dft.XC_energy), ("Nuclear repulsion", dft.Nuclear_repulsion_energy),
                ("Exact exchange", getattr(dft, "Exx_energy", 0.0)), ("ECP", getattr(dft, "ECP_energy", 0.0)),
            ]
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
                st.caption(f"HOMO (orbital {homo}): {dft.mo_energies[homo] * HA_TO_EV:.4f} eV · LUMO (orbital {lumo}): {dft.mo_energies[lumo] * HA_TO_EV:.4f} eV")
            saved = result["settings"]
            st.caption(f"Completed calculation: {saved['xc_functional']} · {saved['basis_set']} · {'SAO' if saved['use_sao_basis'] else 'CAO'} · "
                       f"grid {saved['grid_level']} · {saved['initial_guess'].upper()} guess")

    with tabs[1]:  # Orbitals
        if result is None:
            st.info(need_run)
        else:
            energies_ev = dft.mo_energies * HA_TO_EV
            count = len(energies_ev)
            if st.session_state.ds_orbital is None or not 0 <= int(st.session_state.ds_orbital) < count:
                st.session_state.ds_orbital = homo if homo is not None else 0
            selected = int(st.session_state.ds_orbital)
            xs, start = np.zeros(count), 0
            while start < count:  # place (near-)degenerate levels side by side
                end = start
                while end + 1 < count and abs(energies_ev[end + 1] - energies_ev[start]) < 0.01:
                    end += 1
                width = end - start + 1
                xs[start:end + 1] = (np.arange(width) - (width - 1) / 2) * 0.9
                start = end + 1
            occupied = dft.mo_occupations > 1e-8
            colors = ["#4c78a8" if occ else "#9aa0a6" for occ in occupied]
            colors[selected] = "#ff4b4b"
            diagram = go.Figure(go.Scatter(
                x=xs, y=energies_ev, mode="markers", customdata=np.arange(count),
                marker=dict(symbol="line-ew-open", size=36, color=colors,
                            line=dict(width=[5 if i == selected else 3 for i in range(count)], color=colors)),
                hovertemplate="MO %{customdata} · %{y:.3f} eV<extra></extra>",
            ))
            if homo is not None:
                for index, tag in ((homo, "HOMO"), (lumo, "LUMO")):
                    diagram.add_annotation(x=xs[index] + 0.7, y=energies_ev[index], text=tag, showarrow=False, xanchor="left", font=dict(size=12))
                low, high = energies_ev[homo] - 12, energies_ev[lumo] + 8
                diagram.update_yaxes(range=[max(low, energies_ev.min() - 1), min(high, energies_ev.max() + 1)])
            diagram.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                                  xaxis=dict(visible=False, range=[-3.2, 3.2]), yaxis_title="Orbital energy (eV)",
                                  clickmode="event+select", hovermode="closest")
            st.plotly_chart(diagram, use_container_width=True, key="ds_mo_plot", on_select=pick_orbital_from_plot, selection_mode="points")
            st.caption("Blue: occupied · grey: empty · red: selected. Click a level to select it; drag a box to zoom, double-click to zoom out.")
            st.selectbox("Orbital", list(range(count)), key="ds_orbital", on_change=_store, args=("ds_orbital",),
                         format_func=lambda i: f"MO {i}{' · ' + orbital_tag(i, homo, lumo) if homo is not None else ''} · {energies_ev[i]:.3f} eV · occupation {dft.mo_occupations[i]:g}")
            st.slider("Cube resolution (points per axis)", 30, 50, key="ds_res", on_change=_store, args=("ds_res",),
                      help="More points give smoother surfaces but take longer and make larger files.")
            buttons = st.columns(3)
            buttons[0].button("Show orbital", icon=":material/blur_on:", use_container_width=True,
                              on_click=queue, args=({"kind": "cube", "orbital": selected},))
            buttons[1].button("HOMO & LUMO", icon=":material/compare_arrows:", use_container_width=True, disabled=homo is None,
                              on_click=queue, args=({"kind": "homo_lumo"},))
            buttons[2].button("Density", icon=":material/bubble_chart:", use_container_width=True,
                              on_click=queue, args=({"kind": "cube", "orbital": None},))
            st.caption("Surfaces open in the 3D view, whose menu switches between them; its iso and opacity sliders update instantly.")
            if result["cube_order"]:
                st.markdown("**Generated surfaces**")
                for key in reversed(result["cube_order"]):
                    index, resolution = key
                    name = surface_name(key, homo, lumo)
                    row = st.columns([5, 1, 1], vertical_alignment="center")
                    row[0].write(name)
                    row[1].button("", icon=":material/visibility:", key=f"ds_show_{index}_{resolution}", help=f"Show {name} in the 3D view",
                                  on_click=focus_surface, args=(key,))
                    filename = f"density_{resolution}.cube" if index is None else f"MO_{index}_{resolution}.cube"
                    row[2].download_button("", result["cubes"][key], filename, icon=":material/download:",
                                           key=f"ds_cube_{index}_{resolution}", help=f"Download {filename}")
            with st.expander("All orbital energies"):
                mo_table = pd.DataFrame({
                    "Orbital": np.arange(count),
                    "Label": [orbital_tag(i, homo, lumo) for i in range(count)],
                    "Energy (Ha)": dft.mo_energies,
                    "Energy (eV)": energies_ev,
                    "Occupation": dft.mo_occupations,
                })
                st.dataframe(mo_table, hide_index=True, use_container_width=True, height=300)
                st.download_button("Orbital energies (CSV)", mo_table.to_csv(index=False), "orbital_energies.csv", "text/csv",
                                   icon=":material/download:")

    with tabs[2]:  # Convergence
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

    with tabs[3]:  # Forces
        if result is None:
            st.info(need_run)
        elif result["forces"] is None:
            supported = forces_supported(dft)
            st.markdown("Forces are the negative gradient of the energy with respect to each nuclear position: they show where every atom is pushed.")
            st.button("Compute forces", icon=":material/arrow_outward:", disabled=not supported, on_click=queue, args=({"kind": "forces"},))
            if not supported:
                st.caption("PyFock analytical forces require converged, density-fitted, pure DFT. HF and hybrids currently require numerical forces with additional SCF runs.")
        else:
            forces = np.asarray(result["forces"])
            table = pd.DataFrame(forces, columns=["Fx (Ha/Bohr)", "Fy (Ha/Bohr)", "Fz (Ha/Bohr)"])
            table.insert(0, "Atom", [f"{symbol}{i + 1}" for i, symbol in enumerate(atoms.get_chemical_symbols())])
            table["|F| (Ha/Bohr)"] = np.linalg.norm(forces, axis=1)
            st.dataframe(table, hide_index=True, use_container_width=True)
            left, right = st.columns([3, 1], vertical_alignment="bottom")
            left.slider("Arrow scale in the 3D view", 0.2, 2.0, step=0.1, key="ds_arrow_scale", on_change=_store, args=("ds_arrow_scale",))
            right.download_button("CSV", table.to_csv(index=False), "forces.csv", "text/csv", icon=":material/download:", use_container_width=True)
            if np.linalg.norm(forces, axis=1).max() > 1e-10:
                st.caption("Each arrow starts at its atom and points along its force. All arrows share one display scale, so their relative lengths reflect force magnitudes. F1, F2, … follow the atom order above. Adjusting the scale does not recalculate forces.")
            else:
                st.caption("All forces are effectively zero; no direction arrows are shown.")
            with st.expander("How forces are calculated"):
                st.latex(r"\mathbf{F}_A = -\nabla_{\mathbf{R}_A} E_{\mathrm{tot}}, \qquad F_{A\alpha} = -\frac{\partial E_{\mathrm{tot}}}{\partial R_{A\alpha}},\quad \alpha\in\{x,y,z\}")
                st.markdown("The force on atom **A** is the negative derivative of the total energy with respect to its position **Rₐ**. It points toward decreasing energy. PyFock evaluates analytical derivatives from the saved, converged SCF result, including the basis-motion (Pulay) terms. Forces are reported in **Hartree/Bohr**.")

    with tabs[4]:  # Dipole
        if result is None:
            st.info(need_run)
        elif result["dipole"] is None:
            st.markdown("The dipole moment measures how the molecule's charge is separated, from the nuclei and the saved electron density.")
            st.button("Compute dipole moment", icon=":material/north_east:", on_click=queue, args=({"kind": "dipole"},))
        else:
            dipole = np.asarray(result["dipole"]) * AU_TO_DEBYE
            st.metric("Total dipole", f"{np.linalg.norm(dipole):.5f} Debye")
            st.dataframe(pd.DataFrame({"Component": ["X", "Y", "Z"], "Dipole (Debye)": dipole}), hide_index=True, use_container_width=True)
            if np.linalg.norm(dipole) > 1e-10:
                st.caption("In the 3D view the orange μ arrow starts at the centre of the atoms and points from negative toward positive charge; its length is scaled for visibility.")
            else:
                st.caption("The dipole is effectively zero, so it has no defined direction.")
            with st.expander("How the dipole moment is calculated"):
                st.latex(r"\boldsymbol{\mu} = \sum_A Z_A\mathbf{R}_A - \int \mathbf{r}\,\rho(\mathbf{r})\,d^3r")
                st.latex(r"\mu_\alpha = \sum_A Z_A R_{A\alpha} - \sum_{ij} D_{ji}\langle\chi_i|r_\alpha|\chi_j\rangle, \qquad \alpha\in\{x,y,z\}")
                st.markdown("In atomic units, the dipole is the nuclear contribution minus the electronic contribution. **Zₐ** is the nuclear charge (the effective ionic charge when using an ECP), **Rₐ** is the nuclear position, and **ρ** is the electron number density. **D** is the saved density matrix and **χᵢ** are the atomic basis functions; PyFock evaluates their position integrals without rerunning SCF. Coordinates are measured from the XYZ origin, in Bohr.")
                st.latex(r"1\ e a_0 = 2.541746473\ \mathrm{Debye}, \qquad |\boldsymbol{\mu}|=\sqrt{\mu_x^2+\mu_y^2+\mu_z^2}")

    with tabs[5]:  # Benchmark
        if result is None:
            st.info(need_run)
        elif result["comparison"] is None:
            st.markdown("Repeat the same calculation (molecule, basis, auxiliary basis, functional, grid level) with **PySCF**, an established code, to check PyFock's energy.")
            st.button("Compare with PySCF", icon=":material/balance:", on_click=queue, args=({"kind": "comparison"},))
        else:
            comparison = result["comparison"]
            columns = st.columns(2)
            columns[0].metric("PySCF energy", f"{comparison['energy']:.8f} Ha")
            columns[1].metric("Absolute energy difference", f"{abs(comparison['energy'] - result['energy']) * 1000:.6f} mHa")
            if not comparison["converged"]:
                st.warning("The PySCF reference did not converge.")
            st.caption("Differences of a few µHa come from grids and density-fitting details; much larger ones point to different settings or a convergence problem.")

    with tabs[6]:  # Data
        if result is None:
            st.info(need_run)
        else:
            from calculation_workflow import build_input_script
            python_script = build_input_script(result)
            st.markdown("**Input script** — reproduces this calculation, including every property computed so far.")
            st.code(python_script, language="python")
            files = st.columns(2)
            files[0].download_button("Input script", python_script, "pyfock_calculation.py", "text/x-python", icon=":material/download:", use_container_width=True)
            files[1].download_button("Output log", strip_ansi(result["log"]), "pyfock_output.txt", "text/plain", icon=":material/download:", use_container_width=True)
            more = st.columns(2)
            more[0].download_button("Density matrix (CSV)", pd.DataFrame(result["dmat"]).to_csv(index=False), "density_matrix.csv", "text/csv",
                                    icon=":material/download:", use_container_width=True)
            more[1].download_button("Structure (XYZ)", result["settings"]["xyz_content"], "molecule.xyz", "chemical/x-xyz",
                                    icon=":material/download:", use_container_width=True)
            summary = {
                "settings": result["settings"],
                "pyfock_version": __import__("pyfock").__version__,
                "converged": bool(dft.converged), "iterations": int(dft.niter), "wall_time_s": float(result["elapsed"]),
                "total_energy_Ha": float(result["energy"]),
                "energy_components_Ha": {
                    "kinetic": dft.Kinetic_energy, "nuclear_electron": dft.Nuc_energy, "coulomb": dft.J_energy,
                    "exchange_correlation": dft.XC_energy, "nuclear_repulsion": dft.Nuclear_repulsion_energy,
                    "exact_exchange": getattr(dft, "Exx_energy", 0.0), "ecp": getattr(dft, "ECP_energy", 0.0),
                },
                "homo_index": homo, "lumo_index": lumo,
                "mo_energies_Ha": np.asarray(dft.mo_energies).tolist(), "mo_occupations": np.asarray(dft.mo_occupations).tolist(),
                "scf_energies_Ha": np.asarray(dft.scf_energies, dtype=float).tolist(),
                "forces_Ha_per_Bohr": None if result["forces"] is None else np.asarray(result["forces"]).tolist(),
                "dipole_Debye": None if result["dipole"] is None else (np.asarray(result["dipole"]) * AU_TO_DEBYE).tolist(),
                "pyscf_reference": result["comparison"],
            }
            st.download_button("All results (JSON)", json.dumps(summary, indent=2, default=lambda v: None if v is None else float(v)),
                               "pyfock_results.json", "application/json", icon=":material/download:", use_container_width=True)
            with st.expander("Calculation output"):
                st.code(strip_ansi(result["log"]))
            with st.expander("Density matrix"):
                st.dataframe(pd.DataFrame(result["dmat"]), use_container_width=True)

    with tabs[7]:  # History
        history = st.session_state.get("ds_history", [])
        if not history:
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


    with tabs[8]:  # Learn
        xc = st.session_state.ds_xc
        family, rung, about = FUNCTIONAL_INFO[xc]
        st.markdown("#### The self-consistent field (SCF) cycle")
        st.markdown(
            "1. **Initial guess** — a starting electron density: SANO adds up atomic densities; Core diagonalizes the one-electron Hamiltonian.\n"
            "2. **Build the Kohn–Sham matrix** from that density: kinetic and nuclear terms, the Coulomb repulsion **J** (accelerated by density fitting with the auxiliary basis), and the exchange–correlation potential integrated on a numerical grid (plus exact exchange for HF and hybrids).\n"
            "3. **Solve** the matrix eigenvalue problem for new orbitals and orbital energies.\n"
            "4. **Rebuild the density** from the occupied orbitals, extrapolate with DIIS, and repeat until the energy change falls below the convergence criterion."
        )
        st.latex(r"\left[-\tfrac12\nabla^2 + v_{\mathrm{ext}} + v_{\mathrm H}[\rho] + v_{\mathrm{xc}}[\rho]\right]\phi_i = \varepsilon_i\,\phi_i")
        st.latex(r"\rho(\mathbf r) = 2\sum_{i}^{\mathrm{occ}} |\phi_i(\mathbf r)|^2")
        st.latex(r"\mathbf F\,\mathbf C = \mathbf S\,\mathbf C\,\boldsymbol\varepsilon, \qquad E = T_s + E_{\mathrm{ne}} + J + E_{\mathrm{xc}} + E_{\mathrm{nn}}")
        st.caption("In a basis of atomic orbitals χ, each orbital is φᵢ = Σ C_μi χ_μ; F is the Kohn–Sham (Fock) matrix and S the overlap matrix.")
        st.markdown("#### Jacob's ladder of functionals")
        ladder = pd.DataFrame({
            "Rung": [1, 2, 3, 4, 5],
            "Family": ["LDA", "GGA", "meta-GGA", "Hybrid", "Double hybrid / RPA"],
            "Depends on": ["density ρ", "ρ and its gradient ∇ρ", "ρ, ∇ρ and kinetic energy density τ", "… plus a share of exact exchange", "… plus virtual orbitals"],
            "In this app": ["LDA", "PBE, PBESOL, RPBE, PW91, BP86, BLYP", "R2SCAN, TPSS, M06L, TASK", "B3LYP, PBE0", "—"],
        })
        st.dataframe(ladder, hide_index=True, use_container_width=True)
        rung_text = "is not on the ladder (no correlation)" if rung == 0 else f"is on rung {rung} ({family})"
        st.caption(f"Your choice, **{xc}**, {rung_text}. {about} Higher rungs are usually more accurate and more expensive.")
        st.markdown("#### Basis sets")
        st.dataframe(pd.DataFrame({"Basis set": list(BASIS_INFO), "What it is": list(BASIS_INFO.values())}), hide_index=True, use_container_width=True)
        st.caption("SAO uses spherical (pure) d and f functions (5 and 7 per shell); CAO uses Cartesian ones (6 and 10). The extra Cartesian functions slightly change energies.")
        st.markdown("#### Units")
        st.markdown("1 Hartree = 27.2114 eV = 627.51 kcal/mol = 2625.5 kJ/mol · 1 Bohr = 0.529177 Å · 1 e·a₀ = 2.5417 Debye · forces in Hartree/Bohr.")

st.divider()
st.caption(f"PyFock GUI · DFT Studio · PyFock {__import__('pyfock').__version__} · the classic layout is still on the Home page.")
