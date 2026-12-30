"""Click through every PyFock GUI page so Numba compiles (and caches) the kernels the app uses.

Run this through build_cache.sh, which sets NUMBA_CACHE_DIR and NUMBA_CPU_NAME=generic first.
It drives the real Streamlit pages with streamlit.testing.v1.AppTest, so the cached kernel
signatures are exactly the ones the hosted app hits.
"""
import os
import sys
import time
import traceback
from pathlib import Path

# Drive the pages as the hosted app runs them (one core, its limits), even on a build machine.
os.environ.setdefault("PYFOCK_GUI_MODE", "hosted")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numba_kernel_cache  # noqa: E402, F401  (as on every page: before anything imports numba)
from streamlit.testing.v1 import AppTest  # noqa: E402

import analysis  # noqa: E402
import open_shell  # noqa: E402
from calculation_workflow import functional_needs  # noqa: E402
from dft_options import EMBEDDING_FUNCTIONALS, XC_FUNCTIONALS, default_auxbasis  # noqa: E402

TIMEOUT = 3 * 3600
FAILURES = []

XC_ALL = [xc for xc in XC_FUNCTIONALS if functional_needs(xc) is None]  # what the hosted app offers
BASIS_ALL = ["sto-3g", "sto-6g", "3-21G", "4-31G", "6-31G", "6-31+G", "6-31++G", "cc-pvDZ",
             "def2-SVP", "def2-TZVP"]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def widget(at, kind, label, index=0):
    matches = [w for w in getattr(at, kind) if w.label == label]
    if len(matches) <= index:
        raise LookupError(f"no {kind} labelled {label!r}")
    return matches[index]


def problems(at):
    found = [str(e.value) for e in at.exception]
    found += [str(e.value) for e in at.error]
    return found


def page(path):
    at = AppTest.from_file(str(ROOT / path), default_timeout=TIMEOUT)
    at.run()
    return at


def case(name, fn):
    started = time.perf_counter()
    try:
        issues = fn() or []
    except Exception:
        issues = [traceback.format_exc()]
    elapsed = time.perf_counter() - started
    if issues:
        FAILURES.append((name, issues))
        log(f"FAIL {name} ({elapsed:.1f}s): {issues[0][:300]}")
    else:
        log(f"ok   {name} ({elapsed:.1f}s)")


# --------------------------------------------------------------------------- Home (DFT using PyFock)
def home_setup(at, molecule, basis, xc, ao="SAO", guess="sano", grid=3, d3=False, fitted=True):
    widget(at, "selectbox", "Molecule").set_value(molecule)
    widget(at, "selectbox", "Basis set").set_value(basis)
    widget(at, "selectbox", "Functional").set_value(xc)
    widget(at, "radio", "Atomic orbitals").set_value(ao)
    widget(at, "radio", "Initial guess").set_value(guess)
    widget(at, "toggle", "Density fitting (RI)").set_value(fitted)
    at.run()
    if xc != "HF":
        widget(at, "slider", "Integration grid level").set_value(grid)
    toggle = widget(at, "toggle", "D3 dispersion")
    if not toggle.disabled:
        toggle.set_value(d3)
    at.run()


def home(molecule, basis, xc, ao="SAO", guess="sano", grid=3, forces=True, dipole=True, cubes=True, d3=False, fitted=True):
    at = page("Home.py")
    home_setup(at, molecule, basis, xc, ao, guess, grid, d3, fitted)
    also = (["Forces"] if forces else []) + (["Dipole"] if dipole else []) \
        + (["HOMO & LUMO", "Density"] if cubes else [])
    widget(at, "button_group", "Also compute after the SCF").set_value(also)
    at.run()
    widget(at, "button", "Run SCF").click()
    at.run()
    if "ds_result" not in at.session_state:
        return problems(at) or ["SCF produced no result"]
    return problems(at)


def spin(molecule, basis, xc, iterations=50, level_shift=0.0, cubes=True, **options):
    """An open-shell example (it brings its charge and spin state along) with its spin density."""
    at = page("Home.py")
    home_setup(at, molecule, basis, xc, **options)
    widget(at, "number_input", "Max iterations").set_value(iterations)
    widget(at, "number_input", "Level shift (Ha)").set_value(level_shift)
    widget(at, "button_group", "Also compute after the SCF").set_value(
        ["Forces", "Dipole"] + (["HOMO & LUMO", "Density", "Spin density"] if cubes else []))
    at.run()
    widget(at, "button", "Run SCF").click()
    at.run()
    if "ds_result" not in at.session_state:
        return problems(at) or ["SCF produced no result"]
    if not open_shell.is_polarized(at.session_state["ds_result"]["dft"]):
        return ["the calculation was not spin-polarized"]
    return problems(at)


def analyse(molecule, basis, xc="PBE", ao="SAO", cores=(False, True)):
    """Atomic charges, then the localized orbitals of every scheme from the "Bonds & lone pairs" tab, drawn."""
    at = page("Home.py")
    home_setup(at, molecule, basis, xc, ao)
    widget(at, "number_input", "Max iterations").set_value(50)
    widget(at, "button_group", "Also compute after the SCF").set_value(["Charges"])
    at.run()
    widget(at, "button", "Run SCF").click()
    at.run()
    if "ds_result" not in at.session_state:
        return problems(at) or ["SCF produced no result"]
    if len(at.session_state["ds_result"]["charges"]) != len(analysis.CHARGE_METHODS):
        return problems(at) or ["a charge method is missing"]
    found = 0
    for scheme in analysis.SCHEMES:
        if analysis.scheme_for(scheme, len(at.session_state["ds_result"]["mol"].Zcharges)) != scheme:
            continue
        for with_cores in cores:
            widget(at, "radio", "How to localize").set_value(scheme)
            widget(at, "toggle", "Include the core orbitals").set_value(with_cores)
            at.run()
            widget(at, "button", "Find bonds and lone pairs").click()
            at.run()
            next(b for b in at.button if b.label.startswith("Draw all")).click()
            at.run()
            found += 1
    if len(at.session_state["ds_result"]["localized"]) != found:
        return problems(at) or ["a localization is missing"]
    return problems(at)


def geomopt(molecule, basis, xc, ao="SAO", guess="sano", cycles=2, optimizer="LBFGS", d3=False):
    """A geometry optimization on the Home page; the SCF at the optimized structure follows."""
    at = page("Home.py")
    home_setup(at, molecule, basis, xc, ao, guess, d3=d3)
    widget(at, "radio", "Task").set_value("Optimize geometry")
    at.run()
    widget(at, "selectbox", "Optimizer").set_value(optimizer)
    widget(at, "number_input", "Max cycles").set_value(cycles)
    widget(at, "button_group", "Then compute at the optimized structure").set_value([])
    at.run()
    widget(at, "button", "Optimize geometry").click()
    at.run()
    if "ds_opt" not in at.session_state:
        return problems(at) or ["the optimization produced no result"]
    return problems(at)


# --------------------------------------------------------------------------- FDE and subsystem DFT
def embedding(system, method, basis="sto-3g", xc="PBE", kedf="LC94", fat=0, harris=False, ao="SAO",
              expansion="monomolecular", xc_env="Same", compare=True, fitted=True):
    at = page("pages/1_FDE_and_Subsystem_DFT.py")
    widget(at, "selectbox", "System").set_value(system)
    widget(at, "radio", "Method").set_value(method)
    at.run()
    widget(at, "selectbox", "Functional").set_value(xc)
    widget(at, "selectbox", "Basis set").set_value(basis)
    widget(at, "selectbox", "Kinetic-energy functional").set_value(kedf)
    widget(at, "radio", "Atomic orbitals").set_value(ao)
    widget(at, "toggle", "Density fitting (RI)").set_value(fitted)
    widget(at, "radio", "Basis expansion").set_value(expansion)
    widget(at, "checkbox", "Harris step").set_value(harris)
    widget(at, "checkbox", "Also run Kohn–Sham DFT of the whole system for comparison").set_value(compare)
    if method == "FDE":
        widget(at, "number_input", "Freeze-and-thaw cycles").set_value(fat)
        widget(at, "selectbox", "Environment functional").set_value(xc_env)
    at.run()
    widget(at, "button", f"Run {method}").click()
    at.run()
    if "em_result" not in at.session_state:
        return problems(at) or [f"{method} produced no result"]
    return problems(at)


# --------------------------------------------------------------------------- Molecular integrals
def integrals(molecule, basis, auxbasis="def2-universal-jkfit", sao=False, eri4=True):
    at = page("pages/Molecular_Integrals.py")
    widget(at, "selectbox", "Select example molecule or paste custom XYZ:").set_value(molecule)
    widget(at, "selectbox", "Basis Set:", 0).set_value(basis)
    widget(at, "selectbox", "Basis Set:", 1).set_value(auxbasis)
    widget(at, "checkbox", "Convert to Spherical AOs (SAO)").set_value(sao)
    for label in ["Overlap Integrals (S)", "Kinetic Energy Integrals (T)",
                  "Nuclear Attraction Integrals (V)", "3-Center 2-Electron (3c2e)",
                  "2-Center 2-Electron (2c2e)"]:
        widget(at, "checkbox", label).set_value(True)
    widget(at, "checkbox", "4-Center 2-Electron (ERI)").set_value(eri4)
    at.run()
    widget(at, "button", "🧮 Calculate Integrals").click()
    at.run()
    return problems(at)


# --------------------------------------------------------------------------- Basis functions
def basis_page(basis, molecule_label_prefix="Water"):
    at = page("pages/Basis_Functions.py")
    widget(at, "selectbox", "Basis set").set_value(basis)
    select = widget(at, "selectbox", "Select molecule")
    labels = [o for o in select.options if o.startswith(molecule_label_prefix)]
    if labels:
        select.set_value(labels[0])
    at.run()
    widget(at, "button", "Build basis object").click()
    at.run()
    return problems(at)


# --------------------------------------------------------------------------- XC grid evaluation
def xc_grid(molecule, basis, functional, grid=3, points=1000):
    at = page("pages/XC_Functional_Grid_Evaluation.py")
    widget(at, "selectbox", "Small molecule").set_value(molecule)
    widget(at, "selectbox", "Basis set").set_value(basis)
    widget(at, "slider", "Grid level").set_value(grid)
    widget(at, "select_slider", "Evaluation points").set_value(points)
    widget(at, "selectbox", "XC functional").set_value(functional)
    at.run()
    widget(at, "button", "Generate grid and evaluate XC").click()
    at.run()
    return problems(at)


def main():
    only = set(sys.argv[1:])
    run = lambda section: not only or section in only  # noqa: E731
    t0 = time.perf_counter()

    if run("home"):
        for xc in XC_ALL:
            case(f"home Water def2-SVP {xc} SAO", lambda xc=xc: home("Water", "def2-SVP", xc))
        for xc in ["LDA", "PBE", "R2SCAN", "TPSS", "B3LYP", "HF"]:
            case(f"home Water def2-SVP {xc} CAO", lambda xc=xc: home("Water", "def2-SVP", xc, ao="CAO"))
        for xc in ["PBE", "R2SCAN", "HF", "B3LYP", "CAM-B3LYP", "wB97M-V"]:  # four-center integrals
            for basis in ["sto-3g", "def2-SVP", "def2-TZVP"]:
                case(f"home Water {basis} {xc} no density fitting",
                     lambda xc=xc, b=basis: home("Water", b, xc, cubes=False, fitted=False))
        for molecule in ["AgCl", "Cd dimer"]:
            for xc in ["PBE", "B3LYP", "CAM-B3LYP"]:
                case(f"home {molecule} def2-SVP {xc} no density fitting",
                     lambda m=molecule, xc=xc: home(m, "def2-SVP", xc, cubes=False, fitted=False))
        for xc in ["LDA", "PBE", "HF", "B3LYP"]:
            case(f"home Water def2-SVP {xc} core guess",
                 lambda xc=xc: home("Water", "def2-SVP", xc, guess="core", cubes=False))
        for basis in BASIS_ALL:
            for ao in ["SAO", "CAO"]:
                case(f"home Water {basis} PBE {ao}", lambda b=basis, ao=ao: home("Water", b, "PBE", ao=ao))
        for grid in [0, 1, 2, 4, 5]:
            case(f"home Water def2-SVP R2SCAN grid {grid}",
                 lambda g=grid: home("Water", "def2-SVP", "R2SCAN", grid=g, dipole=False, cubes=False))
        for molecule in ["AgCl", "Cd dimer"]:
            for basis in ["sto-3g", "def2-SVP", "def2-TZVP"]:
                for xc in ["LDA", "PBE", "R2SCAN", "B3LYP", "HF", "CAM-B3LYP", "wB97M-V"]:
                    for ao in ["SAO", "CAO"]:
                        case(f"home {molecule} {basis} {xc} {ao}",
                             # The Cartesian def2-universal-jkfit is linearly dependent for Ag and Cd: no fitted forces.
                             lambda m=molecule, b=basis, xc=xc, ao=ao: home(
                                 m, b, xc, ao=ao, forces=ao == "SAO" or default_auxbasis(xc) != "def2-universal-jkfit"))
        for molecule in ["Hydrogen Sulfide", "Benzene", "Methane"]:
            case(f"home {molecule} def2-SVP PBE", lambda m=molecule: home(m, "def2-SVP", "PBE"))

    if run("spin"):
        for xc in XC_ALL:
            case(f"spin Methyl radical def2-SVP {xc}", lambda xc=xc: spin("Methyl radical", "def2-SVP", xc))
        for xc in ["LDA", "PBE", "R2SCAN", "TPSS", "B3LYP", "HF"]:
            case(f"spin Methyl radical def2-SVP {xc} CAO", lambda xc=xc: spin("Methyl radical", "def2-SVP", xc, ao="CAO"))
        for xc in ["PBE", "R2SCAN", "HF", "B3LYP", "CAM-B3LYP", "wB97M-V"]:
            case(f"spin Hydroxyl radical def2-SVP {xc} no density fitting",
                 lambda xc=xc: spin("Hydroxyl radical", "def2-SVP", xc, cubes=False, fitted=False))
        for xc in ["PBE", "HF"]:
            case(f"spin Methyl radical def2-SVP {xc} core guess",
                 lambda xc=xc: spin("Methyl radical", "def2-SVP", xc, guess="core", cubes=False))
        for basis in BASIS_ALL:
            case(f"spin Oxygen (triplet) {basis} PBE", lambda b=basis: spin("Oxygen (triplet)", b, "PBE"))
        for molecule in ["Nitrogen atom", "Water cation", "Chromium oxide", "Stretched hydrogen"]:
            for xc in ["PBE", "B3LYP"]:
                case(f"spin {molecule} def2-SVP {xc}", lambda m=molecule, xc=xc: spin(m, "def2-SVP", xc))
        case("spin Nitric oxide def2-SVP PBE level shift", lambda: spin("Nitric oxide", "def2-SVP", "PBE", level_shift=0.3))
        for xc in ["LDA", "PBE", "R2SCAN", "HF", "B3LYP", "CAM-B3LYP", "wB97M-V"]:
            case(f"spin geomopt Methyl radical sto-3g {xc}", lambda xc=xc: geomopt("Methyl radical", "sto-3g", xc))
        case("spin geomopt Chromium oxide def2-SVP PBE", lambda: geomopt("Chromium oxide", "def2-SVP", "PBE"))

    if run("analysis"):
        for ao in ["SAO", "CAO"]:
            for basis in ["sto-3g", "def2-SVP", "def2-TZVP"]:
                case(f"analysis Water {basis} {ao}", lambda b=basis, ao=ao: analyse("Water", b, ao=ao))
            case(f"analysis AgCl def2-SVP {ao}", lambda ao=ao: analyse("AgCl", "def2-SVP", ao=ao, cores=(False,)))
            case(f"analysis Methyl radical def2-SVP {ao}", lambda ao=ao: analyse("Methyl radical", "def2-SVP", ao=ao))
        case("analysis Benzene sto-3g", lambda: analyse("Benzene", "sto-3g", cores=(False,)))
        case("analysis Water def2-SVP HF", lambda: analyse("Water", "def2-SVP", "HF"))
        for molecule in ["Nitrogen atom", "Stretched hydrogen", "Chromium oxide"]:
            case(f"analysis {molecule} def2-SVP", lambda m=molecule: analyse(m, "def2-SVP", cores=(False,)))

    if run("integrals"):
        for basis in BASIS_ALL:
            for sao in [False, True]:
                case(f"integrals Water {basis} sao={sao}",
                     lambda b=basis, s=sao: integrals("Water", b, sao=s))
        for aux in ["def2-universal-jfit", "sto-3g", "def2-SVP", "6-31G"]:
            case(f"integrals Water sto-3g aux={aux}", lambda a=aux: integrals("Water", "sto-3g", auxbasis=a))
        for molecule in ["Hydrogen Sulfide", "Ammonia"]:
            case(f"integrals {molecule} def2-SVP", lambda m=molecule: integrals(m, "def2-SVP", sao=True))

    if run("basis"):
        for basis in ["sto-3g", "6-31++G", "cc-pVTZ", "aug-cc-pVDZ", "def2-SVP", "def2-QZVPD"]:
            case(f"basis page Water {basis}", lambda b=basis: basis_page(b))

    if run("xc"):
        functionals = ["LDA exchange + PW correlation", "LDA exchange + VWN correlation",
                       "PBE exchange + correlation", "PBESOL exchange + correlation",
                       "BLYP exchange + correlation", "BP86 exchange + correlation",
                       "RPBE exchange + correlation", "PW91 exchange + correlation",
                       "R2SCAN exchange + correlation", "SCAN exchange + correlation", "TPSS exchange + correlation",
                       "M06L exchange + correlation", "TASK exchange + correlation", "B3LYP, semilocal part",
                       "CAM-B3LYP, semilocal part", "wB97X-V, semilocal part", "wB97M-V, semilocal part"]
        for functional in functionals:
            case(f"xc Water sto-3g {functional}", lambda f=functional: xc_grid("Water", "sto-3g", f))
        for basis in ["sto-6g", "3-21G", "6-31G", "def2-SVP"]:
            for functional in functionals[:3:2]:
                case(f"xc Water {basis} {functional}", lambda b=basis, f=functional: xc_grid("Water", b, f))
        for grid in [0, 5]:
            case(f"xc Methane def2-SVP PBE grid {grid}",
                 lambda g=grid: xc_grid("Methane", "def2-SVP", "PBE exchange + correlation", grid=g, points=4000))

    if run("fde"):
        for method in ["FDE", "sDFT"]:
            for xc in EMBEDDING_FUNCTIONALS:
                case(f"{method} Water trimer sto-3g {xc}", lambda m=method, xc=xc: embedding("Water trimer", m, xc=xc))
            for xc in ["PBE", "PBE0"]:
                case(f"{method} Water trimer def2-SVP {xc} no density fitting",
                     lambda m=method, xc=xc: embedding("Water trimer", m, basis="def2-SVP", xc=xc, fitted=False))
            for kedf in ["TF", "TFVW", "GE2", "APBEK", "REVAPBEK", "TW02", "LLP", "THAKKAR", "LKT", "PG1", "VW"]:
                case(f"{method} Water dimer sto-3g PBE {kedf}", lambda m=method, k=kedf: embedding("Water dimer", m, kedf=k, compare=False))
            for basis in ["6-31G", "def2-SVP"]:
                for ao in ["CAO", "SAO"]:
                    case(f"{method} Water dimer {basis} PBE {ao} Harris",
                         lambda m=method, b=basis, ao=ao: embedding("Water dimer", m, basis=b, ao=ao, harris=True))
            case(f"{method} Water dimer sto-3g PBE supermolecular",
                 lambda m=method: embedding("Water dimer", m, expansion="supermolecular", harris=True))
        case("FDE Water tetramer sto-3g PBE 2 cycles", lambda: embedding("Water tetramer", "FDE", fat=2))
        case("FDE Water trimer sto-3g PBE0 in PBE", lambda: embedding("Water trimer", "FDE", xc="PBE0", xc_env="PBE", fat=1))
        case("sDFT Water hexamer 6-31G PBE", lambda: embedding("Water hexamer", "sDFT", basis="6-31G"))

    if run("d3"):
        for xc in ["PBE", "B3LYP", "TPSS", "M06L"]:
            case(f"home Water def2-SVP {xc} D3", lambda xc=xc: home("Water", "def2-SVP", xc, d3=True, cubes=False))
        case("geomopt Water sto-3g PBE D3", lambda: geomopt("Water", "sto-3g", "PBE", d3=True))

    if run("geomopt"):
        for xc in XC_ALL:
            case(f"geomopt Water sto-3g {xc}", lambda xc=xc: geomopt("Water", "sto-3g", xc))
        for ao in ["SAO", "CAO"]:
            for guess in ["sano", "core"]:
                case(f"geomopt Water def2-SVP PBE {ao} {guess}",
                     lambda ao=ao, g=guess: geomopt("Water", "def2-SVP", "PBE", ao=ao, guess=g))
        case("geomopt Water def2-SVP HF CAO", lambda: geomopt("Water", "def2-SVP", "HF", ao="CAO"))
        for molecule in ["AgCl", "Cd dimer"]:
            for xc in ["PBE", "R2SCAN", "HF"]:
                case(f"geomopt {molecule} def2-SVP {xc}", lambda m=molecule, xc=xc: geomopt(m, "def2-SVP", xc))
        case("geomopt Methane 6-31G LDA", lambda: geomopt("Methane", "6-31G", "LDA"))

    log(f"warm-up finished in {(time.perf_counter() - t0) / 60:.1f} min with {len(FAILURES)} failing case(s)")
    for name, issues in FAILURES:
        print(f"--- {name}\n{issues[0][:2000]}", flush=True)


if __name__ == "__main__":
    main()
