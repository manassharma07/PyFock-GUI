"""Frozen-density embedding (FDE) and subsystem DFT (sDFT) with PyFock.

A cluster of molecules is split into subsystems, each with its own orbitals. FDE solves an
active subsystem in the frozen density of its environment (optionally with freeze-and-thaw
cycles); sDFT relaxes all subsystems together. A Kohn-Sham calculation of the whole system can
be run alongside to show what the embedding approximations cost and save.
"""
import numba_kernel_cache  # noqa: F401  (must run before numba/pyfock are imported)

import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ase.data.colors import jmol_colors

import deployment
import mol_viewer
from calculation_workflow import gpu_status, use_gpu_for
from dft_options import (
    BASIS_INFO, BASIS_SETS, DEFAULT_AUXBASIS_SETS, EMBEDDING_EXAMPLES, EMBEDDING_FUNCTIONALS, FUNCTIONAL_INFO, KINETIC_FUNCTIONALS,
    default_auxbasis,
)
from embedding_workflow import FDE_ENERGY_TERMS, SDFT_ENERGY_TERMS, build_embedding_script, detect_fragments, parse
from gui_common import PYFOCK_ICON, calculation_turn, page_title, render_sidebar
from shared_server import capture_output

st.set_page_config(page_title="FDE and subsystem DFT · PyFock GUI", page_icon=str(PYFOCK_ICON), layout="wide")
render_sidebar()

HA_TO_KCAL = 627.5094740631
METHODS = {"FDE": "Frozen-density embedding (FDE)", "sDFT": "Subsystem DFT (sDFT)"}
PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#eeca3b", "#b279a2", "#ff9da6", "#9d755d", "#bab0ac"]
EXAMPLE_CHOICES = list(EMBEDDING_EXAMPLES) + ["Custom"]
DEFAULTS = {
    "em_system": "Water trimer", "em_xyz_custom": "", "em_method": "FDE", "em_active": [0], "em_fat": 0, "em_xc_env": "Same",
    "em_xc": "PBE", "em_basis": "sto-3g", "em_kedf": "LC94", "em_aux": "def2-universal-jfit", "em_df": True, "em_grid": 3, "em_conv": 1e-6,
    "em_maxit": 50, "em_expansion": "monomolecular", "em_harris": False, "em_ao": "SAO", "em_compare": True,
    "em_gpu": False, "em_colour": True,
}

st.markdown(
    """
    <style>
      .block-container { padding-top: 2.4rem; }
      div[data-testid="stMetric"] { background: rgba(128, 128, 128, 0.07); border: 1px solid rgba(128, 128, 128, 0.2);
                                    border-radius: 10px; padding: 8px 12px; }
      div[data-testid="stMetricValue"] { font-size: 1.3rem; }
      @media (min-width: 1000px) {
        div[data-testid="stColumn"]:has(#em-viewer-column) { position: sticky; top: 3.75rem; align-self: flex-start; }
      }
      @media (max-width: 999px) {
        div[data-testid="stHorizontalBlock"]:has(#em-viewer-column) { flex-direction: column; }
        div[data-testid="stHorizontalBlock"]:has(#em-viewer-column) > div[data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; }
      }
      @media (max-width: 640px) {
        div[data-testid="stColumn"]:has(#em-viewer-column) iframe { height: 380px !important; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[data-testid="stMetric"]) { flex-direction: row; flex-wrap: wrap; gap: 0.6rem; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[data-testid="stMetric"]) > div[data-testid="stColumn"] {
          min-width: calc(50% - 0.6rem) !important; width: calc(50% - 0.6rem) !important; flex: 1 1 calc(50% - 0.6rem) !important; }
        /* Keep the molecule picker and its icon buttons on one line. */
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:first-child #em-sys-row) { flex-direction: row !important; flex-wrap: nowrap !important; gap: 0.4rem; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:first-child #em-sys-row) > div[data-testid="stColumn"] { width: auto !important; min-width: 0 !important; flex: 0 0 3rem !important; }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:first-child #em-sys-row) > div[data-testid="stColumn"]:first-child { flex: 1 1 0% !important; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _keep(key, default):
    st.session_state[key] = st.session_state.get("_keep_" + key, default)


def _store(key):
    st.session_state["_keep_" + key] = st.session_state[key]


def functional_changed():
    """The auxiliary basis follows the functional (exact exchange needs the larger set) unless it is one the user typed."""
    _store("em_xc")
    if st.session_state.get("_keep_em_aux", DEFAULTS["em_aux"]).strip().lower() in DEFAULT_AUXBASIS_SETS:
        st.session_state["_keep_em_aux"] = st.session_state["em_aux"] = default_auxbasis(st.session_state.em_xc)


for _key, _default in DEFAULTS.items():
    _keep(_key, _default)
if st.session_state.em_system not in EXAMPLE_CHOICES:
    st.session_state.em_system = DEFAULTS["em_system"]
XYZ_KEY = "em_xyz_custom" if st.session_state.em_system == "Custom" else f"em_xyz_{st.session_state.em_system}"
if XYZ_KEY != "em_xyz_custom":
    _keep(XYZ_KEY, EMBEDDING_EXAMPLES[st.session_state.em_system])


def load_upload():
    upload = st.session_state.get("em_upload")
    if upload is not None:
        for key, value in (("em_xyz_custom", upload.getvalue().decode("utf-8", errors="replace")), ("em_system", "Custom")):
            st.session_state[key] = value
            _store(key)


def blend(color_a, color_b, weight):
    a = np.array([int(color_a[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    b = np.array([int(color_b[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in (1 - weight) * a + weight * b)


def element_colour(number):
    return "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in jmol_colors[number])


def strip_ansi(text):
    import re
    return re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])").sub("", text)


def queue_run():
    st.session_state.em_pending = True


# ---------------------------------------------------------------- system and settings
xyz_text = st.session_state[XYZ_KEY]
atoms, atoms_error = None, None
if xyz_text.strip():
    try:
        atoms = parse(xyz_text)
    except Exception as exc:
        atoms_error = f"Could not read the XYZ coordinates: {exc}"
else:
    atoms_error = "Paste or upload the XYZ coordinates of a cluster to begin."
fragments = detect_fragments(atoms) if atoms is not None else []
fragment_names = [f"{i + 1} · {atoms[members].get_chemical_formula()} (atoms {members[0] + 1}–{members[-1] + 1})"
                  if members == list(range(members[0], members[-1] + 1)) else
                  f"{i + 1} · {atoms[members].get_chemical_formula()} ({len(members)} atoms)"
                  for i, members in enumerate(fragments)]
active_fragments = [i for i in (st.session_state.em_active or []) if i < len(fragments)]
if fragments and not active_fragments:
    active_fragments = [0]
st.session_state.em_active = active_fragments
method = st.session_state.em_method if st.session_state.em_method in METHODS else "FDE"
active_atoms = sorted(a for i in active_fragments for a in fragments[i]) if fragments else []
xc = st.session_state.em_xc if st.session_state.em_xc in EMBEDDING_FUNCTIONALS else "PBE"
settings = dict(
    xyz_content=xyz_text, method=method, active_atoms=active_atoms, subsystems=fragments,
    xc=xc, xc_env=None if st.session_state.em_xc_env == "Same" or method != "FDE" else st.session_state.em_xc_env,
    kedf=st.session_state.em_kedf, basis_set=st.session_state.em_basis, auxbasis=st.session_state.em_aux,
    density_fitting=bool(st.session_state.em_df),
    grid_level=int(st.session_state.em_grid), conv_crit=float(st.session_state.em_conv), max_iterations=int(st.session_state.em_maxit),
    fat_cycles=int(st.session_state.em_fat) if method == "FDE" else 0, basis_expansion=st.session_state.em_expansion,
    harris_step=bool(st.session_state.em_harris), use_sao_basis=st.session_state.em_ao == "SAO", ncores=deployment.cores(),
)
problem = None
if atoms is not None:
    if len(fragments) < 2:
        problem = "Embedding needs at least two fragments (molecules that are not bonded to each other)."
    elif method == "FDE" and len(active_fragments) >= len(fragments):
        problem = "Leave at least one fragment in the environment."
    elif int(atoms.get_atomic_numbers().sum()) % 2:
        problem = "This system has an odd number of electrons; FDE and sDFT here need closed-shell subsystems."
    elif any(int(atoms[members].get_atomic_numbers().sum()) % 2 for members in fragments):
        problem = "Every fragment needs an even number of electrons (closed-shell subsystems)."
    elif settings["harris_step"] and settings["xc_env"] is not None:
        problem = "The Harris step needs one functional for the whole system: set the environment functional to “Same”."
if st.session_state.get("em_result") is not None and st.session_state.em_result["settings"] != settings:
    if {**st.session_state.em_result["settings"], "ncores": settings["ncores"]} == settings:
        st.session_state.em_result["settings"]["ncores"] = settings["ncores"]  # only the core count changed: keep the results
    else:
        st.session_state.pop("em_result")
gpu_wanted = bool(st.session_state.em_gpu)
gpu_here, gpu_reason = gpu_status()

# ---------------------------------------------------------------- page
title_col, guide_col = st.columns([3, 1], vertical_alignment="bottom")
with title_col:
    page_title("FDE and subsystem DFT")
    st.caption("Split a molecular cluster into subsystems with their own orbitals: embed an active molecule in the frozen "
               "density of its environment (FDE), or relax all molecules together (subsystem DFT).")
with guide_col:
    with st.popover("Guide", icon=":material/school:", use_container_width=True):
        st.markdown(
            "**1 · System** — a cluster of molecules; the page finds its fragments (molecules not bonded to each other).  \n"
            "**2 · Subsystems** — FDE: pick the active fragment(s), the rest is the frozen environment. sDFT: every fragment is a subsystem.  \n"
            "**3 · Method** — the functional, the basis set and the kinetic-energy functional of the non-additive kinetic term.  \n"
            "**4 · Run** — optionally with Kohn–Sham DFT of the whole system, to see the error and the cost of embedding.  \n\n"
            "Open **Learn** for the theory."
        )

view_col, work_col = st.columns([1, 1], gap="large")
with view_col:
    st.markdown('<span id="em-viewer-column"></span>', unsafe_allow_html=True)
    status_area = st.container()

if st.session_state.pop("em_pending", False) and atoms is not None and problem is None:
    from embedding_workflow import run_embedding, run_kohn_sham_reference
    on_gpu = use_gpu_for({"use_gpu": gpu_wanted})
    log = io.StringIO()
    with calculation_turn(status_area) as turn, status_area:
        turn.take()
        with st.status(f"Running {method}…", expanded=False) as status:
            try:
                with capture_output(log):
                    outcome = run_embedding(dict(settings, use_gpu=on_gpu))
                    outcome["settings"] = dict(settings)
                    if st.session_state.em_compare:
                        status.update(label="Running Kohn–Sham DFT of the whole system for comparison…")
                        outcome["reference"] = run_kohn_sham_reference(dict(settings, use_gpu=on_gpu))
                outcome["log"] = log.getvalue()
                outcome["ran_on_gpu"] = on_gpu
                outcome["gpu_requested"] = gpu_wanted
                st.session_state.em_result = outcome
                st.session_state.pop("em_error", None)
                status.update(label=f"{method} {'converged' if outcome['converged'] else 'did not converge'} · {outcome['elapsed']:.1f} s · "
                                    f"{'GPU' if on_gpu else 'CPU'}", state="complete" if outcome["converged"] else "error")
            except Exception as exc:
                st.session_state.em_error = (str(exc), log.getvalue())
                st.session_state.pop("em_result", None)
                status.update(label=f"{method} failed", state="error")

result = st.session_state.get("em_result")

with view_col:
    if atoms is None:
        st.info(atoms_error)
    else:
        colours = None
        if st.session_state.em_colour and fragments:
            colours = [element_colour(z) for z in atoms.get_atomic_numbers()]
            for index, members in enumerate(fragments):
                for atom in members:
                    if method == "FDE":
                        if index not in active_fragments:  # the frozen environment, faded
                            colours[atom] = blend(colours[atom], "#8a94a6", 0.72)
                    else:
                        colours[atom] = blend(colours[atom], PALETTE[index % len(PALETTE)], 0.6)
        mol_viewer.show(mol_viewer.scene_html(atoms, toolbar=True, atom_colors=colours, name=f"{atoms.get_chemical_formula()}-{method}"),
                        height=470)
        if method == "FDE":
            st.caption(f"**Active:** {', '.join(fragment_names[i].split(' · ')[1] for i in active_fragments) if active_fragments else '–'}"
                       f" in element colours · **environment** ({len(fragments) - len(active_fragments)} fragments) faded. "
                       "Click atoms to measure distances and angles.")
        else:
            st.caption(f"{len(fragments)} subsystems, each tinted with its own colour. Click atoms to measure distances and angles.")
        st.toggle("Colour by subsystem", key="em_colour", on_change=_store, args=("em_colour",))
    if problem and atoms is not None:
        st.warning(problem, icon=":material/info:")
    if st.session_state.get("em_error") is not None:
        message, error_log = st.session_state.em_error
        st.error(f"Calculation failed: {message}")
        with st.expander("Output of the failed calculation"):
            st.code(strip_ansi(error_log))

with work_col:
    with st.container(border=True):
        st.markdown("##### 1 · System")
        pick, edit, upload = st.columns([6, 1, 1], vertical_alignment="bottom")
        pick.markdown('<span id="em-sys-row"></span>', unsafe_allow_html=True)
        pick.selectbox("System", EXAMPLE_CHOICES, key="em_system", on_change=_store, args=("em_system",), label_visibility="collapsed")
        with edit.popover("", icon=":material/edit:", help="Edit the XYZ coordinates", use_container_width=True):
            st.text_area("XYZ coordinates", key=XYZ_KEY, height=240, on_change=_store, args=(XYZ_KEY,),
                         help="Line 1: number of atoms. Line 2: a title. Then one line per atom: element and x, y, z in Å.")
        with upload.popover("", icon=":material/upload_file:", help="Upload an .xyz file", use_container_width=True):
            st.file_uploader("Upload an .xyz file", type=["xyz"], key="em_upload", on_change=load_upload)
        if atoms is not None:
            st.caption(f"{atoms.get_chemical_formula()} · {len(atoms)} atoms · {len(fragments)} fragments found (atoms closer than "
                       "1.25 × the sum of their covalent radii are bonded)")
        elif atoms_error:
            st.caption(f":red[{atoms_error}]")

        st.markdown("##### 2 · Subsystems")
        st.radio("Method", list(METHODS), key="em_method", format_func=METHODS.get, on_change=_store, args=("em_method",),
                 horizontal=True, label_visibility="collapsed",
                 help="FDE: one active subsystem in the frozen density of the environment. sDFT: every fragment relaxed in the density of all others.")
        if method == "FDE":
            st.multiselect("Active subsystem", list(range(len(fragments))), key="em_active", format_func=lambda i: fragment_names[i],
                           on_change=_store, args=("em_active",), disabled=not fragments,
                           help="The fragment(s) whose orbitals are optimized in the embedding potential. All other fragments form the environment.")
            fde_cols = st.columns(2)
            fde_cols[0].number_input("Freeze-and-thaw cycles", min_value=0, max_value=deployment.limit("freeze_and_thaw_cycles"), key="em_fat", on_change=_store, args=("em_fat",),
                                     help="0: the environment keeps the density of its isolated calculation. Each cycle relaxes the environment "
                                          "in the active density, then the active subsystem again, until the energy stops changing.")
            fde_cols[1].selectbox("Environment functional", ["Same"] + EMBEDDING_FUNCTIONALS, key="em_xc_env", on_change=_store,
                                  args=("em_xc_env",), help="A cheaper functional for a large environment, e.g. PBE0 for the active "
                                                            "molecule and PBE for the environment.")
        else:
            st.caption(f"Every fragment is a subsystem ({len(fragments)} in all). Each has its own orbitals and basis functions and is "
                       "embedded in the density of all the others; all are relaxed together.")

        st.markdown("##### 3 · Method")
        left, right = st.columns(2)
        left.selectbox("Functional", EMBEDDING_FUNCTIONALS, key="em_xc", on_change=functional_changed,
                       format_func=lambda k: k if FUNCTIONAL_INFO[k][0] == k else f"{k} · {FUNCTIONAL_INFO[k][0]}",
                       help="Exchange–correlation functional of the subsystems. The non-additive XC term uses its LDA/GGA part.")
        right.selectbox("Basis set", BASIS_SETS, key="em_basis", on_change=_store, args=("em_basis",),
                        help="Gaussian functions that build each subsystem's orbitals."
                             + (f" The hosted app allows up to {deployment.HOSTED_LIMITS['basis_functions']} basis functions "
                                "for the whole system." if deployment.hosted() else ""))
        st.selectbox("Kinetic-energy functional", list(KINETIC_FUNCTIONALS), key="em_kedf", on_change=_store, args=("em_kedf",),
                     format_func=lambda k: f"{k} · {KINETIC_FUNCTIONALS[k]}",
                     help="Approximates the non-additive kinetic energy T_s[ρ] − Σ T_s[ρ_I], the one term no subsystem's orbitals give exactly.")
        switch_col, adv_col = st.columns([1, 1], vertical_alignment="bottom")
        switch_col.toggle("GPU", key="em_gpu", on_change=_store, args=("em_gpu",),
                          help="Run on an NVIDIA GPU through CuPy. Where there is none, the calculation runs on the CPU and the script is written for the GPU.")
        with adv_col.popover("Advanced", icon=":material/tune:", use_container_width=True):
            st.toggle("Density fitting (RI)", key="em_df", on_change=_store, args=("em_df",),
                      help="On: the Coulomb term, and the exact exchange of hybrid subsystems, are fitted in an auxiliary basis; much "
                           "faster, with a very small error. Off: exact four-center integrals, also in the Kohn–Sham comparison.")
            st.text_input("Auxiliary basis", key="em_aux", on_change=_store, args=("em_aux",), disabled=not st.session_state.em_df,
                          help="Density fitting of the total density for the Coulomb term. Not used when density fitting is off.")
            st.slider("Integration grid level", 0, 5, key="em_grid", on_change=_store, args=("em_grid",))
            st.number_input("Convergence criterion (Ha)", min_value=1e-8, max_value=1e-3, key="em_conv", format="%.1e", on_change=_store, args=("em_conv",))
            st.number_input("Max iterations (per SCF / cycles)", min_value=5, max_value=deployment.limit("embedding_iterations"), key="em_maxit", on_change=_store, args=("em_maxit",))
            st.radio("Basis expansion", ["monomolecular", "supermolecular"], key="em_expansion", on_change=_store, args=("em_expansion",),
                     horizontal=True, help="Monomolecular: each subsystem uses the basis functions of its own atoms (cheap, the usual choice). "
                                           "Supermolecular: every subsystem uses all basis functions (more accurate, costlier than Kohn–Sham).")
            st.radio("Atomic orbitals", ["SAO", "CAO"], key="em_ao", on_change=_store, args=("em_ao",), horizontal=True,
                     help="SAO: spherical (pure) functions — 5 d and 7 f components. CAO: Cartesian — 6 d and 10 f components.")
            st.checkbox("Harris step", key="em_harris", on_change=_store, args=("em_harris",),
                        help="Evaluate the Kohn–Sham energy of the whole system once on the sum of the subsystem densities: "
                             "much closer to full Kohn–Sham than the embedding energy itself.")
        if gpu_wanted and not gpu_here:
            st.caption(f":material/memory: GPU is on, but {gpu_reason} here: calculations run on the **CPU**. The script uses the GPU.")

        st.markdown("##### 4 · Run")
        st.checkbox("Also run Kohn–Sham DFT of the whole system for comparison", key="em_compare", on_change=_store, args=("em_compare",),
                    help="Shows the error of the embedding approximations and how the cost compares.")
        st.button(f"Run {method}", icon=":material/play_arrow:", type="primary", use_container_width=True,
                  disabled=atoms is None or problem is not None, on_click=queue_run)

    tabs = st.tabs([":material/insights: Summary", ":material/stacked_bar_chart: Energy terms", ":material/trending_down: Convergence",
                    ":material/grid_on: Embedding potential", ":material/description: Data", ":material/school: Learn"])
    need_run = "Run the calculation to see this."

    with tabs[0]:
        if result is None:
            st.info(need_run)
        else:
            s = result["settings"]
            if result["converged"]:
                st.success(f"{s['method']} converged in {result['elapsed']:.2f} s.", icon=":material/check_circle:")
            else:
                st.warning(f"{s['method']} did not converge; increase the iterations or check the system.")
            if result.get("gpu_requested") and not result.get("ran_on_gpu"):
                st.info(f"This calculation ran on the **CPU**, not a GPU: {gpu_reason} on this machine. "
                        "The script under Data is written for the GPU.", icon=":material/memory:")
            reference = result.get("reference")
            row = st.columns(2)
            row[0].metric(f"{s['method']} energy", f"{result['energy']:.8f} Ha")
            if reference:
                error = result["energy"] - reference["energy"]
                row[1].metric("Kohn–Sham energy", f"{reference['energy']:.8f} Ha", help="The whole system in one Kohn–Sham calculation.")
                row = st.columns(2)
                row[0].metric(f"{s['method']} − KS", f"{error * 1000:+.3f} mHa", help=f"{error * HA_TO_KCAL:+.3f} kcal/mol")
                row[1].metric("Time (embedding / KS)", f"{result['elapsed']:.1f} s / {reference['elapsed']:.1f} s")
            else:
                row[1].metric("Wall time", f"{result['elapsed']:.2f} s")
            if result.get("harris_energy") is not None:
                row = st.columns(2)
                row[0].metric("Harris energy", f"{result['harris_energy']:.8f} Ha")
                if reference:
                    row[1].metric("Harris − KS", f"{(result['harris_energy'] - reference['energy']) * 1000:+.3f} mHa")
            e = result["energies"]
            st.caption(f"Non-additive kinetic energy {e.get('kinetic_nonadditive', 0.0) * 1000:+.3f} mHa · non-additive XC "
                       f"{e.get('xc_nonadditive', 0.0) * 1000:+.3f} mHa · {s['xc']} with {s['kedf']} · {s['basis_set']} "
                       f"({result['basis_functions']} basis functions) · {'SAO' if s['use_sao_basis'] else 'CAO'} · "
                       f"{'density fitting' if s.get('density_fitting', True) else 'no density fitting'} · {s['basis_expansion']} expansion")
            if s["method"] == "FDE":
                st.caption(f"Active subsystem: atoms {', '.join(str(i + 1) for i in s['active_atoms'])} · "
                           f"{result.get('electrons_active', 0):.4f} electrons · freeze-and-thaw cycles: {s['fat_cycles']}")
            else:
                st.caption(f"{result.get('nsub', len(s['subsystems']))} subsystems · {result.get('iterations', 0)} cycles")
            if reference:
                st.caption("The difference to Kohn–Sham comes from the approximate non-additive kinetic energy and, in the monomolecular "
                           "expansion, from each subsystem using only its own basis functions.")

    with tabs[1]:
        if result is None:
            st.info(need_run)
        else:
            terms = FDE_ENERGY_TERMS if result["settings"]["method"] == "FDE" else SDFT_ENERGY_TERMS
            rows = [(label, result["energies"][key]) for key, label in terms
                    if isinstance(result["energies"].get(key), float) and abs(result["energies"][key]) > 0]
            table = pd.DataFrame({"Term": [r[0] for r in rows], "Energy (Ha)": [r[1] for r in rows]})
            st.dataframe(table.style.format({"Energy (Ha)": "{:.8f}"}), hide_index=True, use_container_width=True)
            bars = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h",
                                    marker_color=["#f58518" if "Non-additive" in r[0] else ("#4c78a8" if r[1] < 0 else "#e45756") for r in rows],
                                    hovertemplate="%{y}: %{x:.6f} Ha<extra></extra>"))
            bars.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Energy (Ha)", yaxis=dict(autorange="reversed"))
            st.plotly_chart(bars, use_container_width=True)
            st.caption("Orange: the non-additive terms, the only places where the subsystems interact beyond electrostatics. "
                       "The sum of all terms is the total energy.")
            e = result["energies"]
            if result["settings"]["method"] == "FDE" and "embedding_potential_expectation" in e:
                st.caption(f"⟨ρ_A | v_emb⟩ = {e['embedding_potential_expectation']:.8f} Ha · energy of the active subsystem in the "
                           f"fixed embedding potential: {e.get('active_in_embedding_potential', float('nan')):.8f} Ha")

    with tabs[2]:
        if result is None:
            st.info(need_run)
        elif result["settings"]["method"] == "FDE":
            energies = result.get("fat_energies") or []
            if len(energies) > 1:
                figure = go.Figure(go.Scatter(x=list(range(len(energies))), y=energies, mode="lines+markers", line=dict(color="#4c78a8", width=2)))
                figure.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), title="Total energy per freeze-and-thaw cycle",
                                     xaxis_title="Cycle (0: environment frozen at its isolated density)", yaxis_title="Energy (Ha)")
                st.plotly_chart(figure, use_container_width=True)
                st.caption(f"Relaxing the environment lowered the energy by {(energies[0] - energies[-1]) * 1000:.3f} mHa. "
                           + ("The cycles converged." if result.get("fat_converged") else "Add cycles if the energy is still changing."))
            else:
                st.info("Without freeze-and-thaw cycles the environment keeps the density of its isolated calculation. "
                        "Set *Freeze-and-thaw cycles* above 0 to relax it in the field of the active subsystem.")
            if result.get("active_orbital_energies"):
                with st.expander("Orbital energies of the active subsystem"):
                    st.dataframe(pd.DataFrame({"Orbital": range(len(result["active_orbital_energies"])),
                                               "Energy (Ha)": result["active_orbital_energies"]}), hide_index=True, use_container_width=True)
        else:
            energies = np.asarray(result.get("scf_energies") or [], dtype=float)
            if len(energies):
                figure = go.Figure(go.Scatter(x=np.arange(1, len(energies) + 1), y=energies, mode="lines+markers", line=dict(color="#4c78a8", width=2)))
                figure.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Total energy per cycle",
                                     xaxis_title="Cycle (all subsystems relaxed once)", yaxis_title="Energy (Ha)")
                st.plotly_chart(figure, use_container_width=True)
            if len(energies) > 1:
                steps = go.Figure(go.Scatter(x=np.arange(2, len(energies) + 1), y=np.maximum(np.abs(np.diff(energies)), 1e-16),
                                             mode="lines+markers", line=dict(color="#e45756", width=2)))
                steps.add_hline(y=result["settings"]["conv_crit"], line_dash="dash", line_color="#9aa0a6", annotation_text="criterion")
                steps.update_layout(height=240, margin=dict(l=10, r=10, t=30, b=10), title="|ΔE| per cycle (log scale)",
                                    xaxis_title="Cycle", yaxis_title="|ΔE| (Ha)", yaxis_type="log")
                st.plotly_chart(steps, use_container_width=True)

    with tabs[3]:
        if result is None:
            st.info(need_run)
        elif result["settings"]["method"] != "FDE":
            st.info("In subsystem DFT every subsystem has its own embedding potential, built from all the others in every cycle. "
                    "Run FDE to see and download the embedding potential of an active subsystem.")
        else:
            matrix = result["embedding_potential"]
            heat = go.Figure(go.Heatmap(z=matrix, colorscale="RdBu", zmid=0, colorbar=dict(title="Ha")))
            heat.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), title="Embedding potential matrix ⟨χ_μ|v_emb|χ_ν⟩",
                               xaxis_title="basis function ν", yaxis_title="basis function μ", yaxis=dict(autorange="reversed"))
            st.plotly_chart(heat, use_container_width=True)
            st.caption(f"{matrix.shape[0]} × {matrix.shape[1]} matrix in the Cartesian basis functions of the active subsystem: the "
                       "environment's nuclei, its Coulomb potential and the non-additive XC and kinetic potentials. Add it to the "
                       "active subsystem's Hamiltonian in any program for a wave-function-in-DFT calculation.")
            if result.get("embedding_potential_npz"):
                st.download_button("Embedding potential (NumPy .npz)", result["embedding_potential_npz"], "embdpot.npz",
                                   "application/octet-stream", icon=":material/download:", use_container_width=True)

    with tabs[4]:
        if result is None:
            st.info(need_run)
        else:
            script = build_embedding_script(result["settings"], use_gpu=gpu_wanted, with_reference=bool(result.get("reference")))
            st.markdown("**Input script** — reproduces this calculation" + (", written for the GPU." if gpu_wanted else "."))
            st.code(script, language="python")
            files = st.columns(2)
            files[0].download_button("Input script", script, f"pyfock_{result['settings']['method'].lower()}.py", "text/x-python",
                                     icon=":material/download:", use_container_width=True)
            files[1].download_button("Output log", strip_ansi(result["log"]), "pyfock_embedding_output.txt", "text/plain",
                                     icon=":material/download:", use_container_width=True)
            summary = {k: v for k, v in result.items() if k not in ("embedding_potential", "embedding_potential_npz", "log")}
            summary["pyfock_version"] = __import__("pyfock").__version__
            st.download_button("All results (JSON)", json.dumps(summary, indent=2, default=float), "pyfock_embedding_results.json",
                               "application/json", icon=":material/download:", use_container_width=True)
            with st.expander("Calculation output"):
                st.code(strip_ansi(result["log"]))

    with tabs[5]:
        st.markdown("#### Subsystems instead of one big system")
        st.markdown("The electron density is written as a sum of subsystem densities, ρ = Σ ρ_I, each built from its own orbitals. "
                    "Kinetic, Coulomb and exchange–correlation energies of each subsystem are computed exactly as in Kohn–Sham DFT; what "
                    "is missing are the **non-additive** parts, which an approximate density functional supplies:")
        st.latex(r"E[\{\rho_I\}] = \sum_I T_s[\rho_I] + V_{ne}[\rho] + J[\rho] + \sum_I E_{xc}[\rho_I] + E_{xc}^{\mathrm{nadd}} + T_s^{\mathrm{nadd}} + E_{nn}")
        st.latex(r"F^{\mathrm{nadd}}[\{\rho_I\}] = F\Big[\sum_I \rho_I\Big] - \sum_I F[\rho_I]")
        st.markdown("#### Frozen-density embedding")
        st.markdown("The active subsystem A is solved in the field of a frozen environment density ρ_B. Its Kohn–Sham equations get one "
                    "extra term, the embedding potential:")
        st.latex(r"v_{\mathrm{emb}}^A = v_{\mathrm{nuc}}^B + v_J[\rho_B] + \frac{\delta E_{xc}^{\mathrm{nadd}}}{\delta\rho_A} + \frac{\delta T_s^{\mathrm{nadd}}}{\delta\rho_A}")
        st.markdown("Freeze-and-thaw cycles swap the roles: the environment is relaxed in the field of A, then A again, until the energy "
                    "is stationary. Subsystem DFT relaxes all subsystems at once, each in the potential of all the others.")
        st.markdown("#### Why it is cheaper")
        st.markdown("In the monomolecular expansion each subsystem uses only its own basis functions: the matrices are small blocks, and "
                    "the cost grows linearly with the number of molecules instead of steeply with the size of the whole system. The price "
                    "is the approximate kinetic-energy functional, whose error the comparison with Kohn–Sham DFT shows.")
        st.markdown("#### Kinetic-energy functionals")
        st.dataframe(pd.DataFrame({"Name": list(KINETIC_FUNCTIONALS), "Functional": list(KINETIC_FUNCTIONALS.values())}),
                     hide_index=True, use_container_width=True)
        st.caption("LC94 (PW91k) is the usual choice for weakly bound molecules such as water clusters; Thomas–Fermi alone is cruder. "
                   "No approximate functional is reliable across covalent bonds, so subsystems should be whole molecules.")
        st.markdown("#### Basis sets")
        st.dataframe(pd.DataFrame({"Basis set": list(BASIS_INFO), "What it is": list(BASIS_INFO.values())}), hide_index=True, use_container_width=True)

st.divider()
st.caption(f"PyFock GUI · FDE and subsystem DFT · PyFock {__import__('pyfock').__version__}")
