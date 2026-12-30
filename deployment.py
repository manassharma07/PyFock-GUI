"""Whether the GUI runs as the hosted app (Streamlit Community Cloud) or on the user's own computer.

The hosted app runs on a small shared machine, so it keeps calculations small (one core, at most 120
basis functions, ...). On your own computer these limits are off and the number of CPU cores is yours
to choose in the sidebar.

Set PYFOCK_GUI_MODE=hosted to keep the limits anyway (e.g. on a public server of your own), or
PYFOCK_GUI_MODE=local to lift them where the detection below takes a machine for the hosted app.
"""
import functools
import os
from pathlib import Path

# The hosted app's limits. A local run has none (None).
HOSTED_LIMITS = {
    "basis_functions": 120,            # SCF, forces, geometry optimization, FDE and subsystem DFT
    "integral_basis_functions": 40,    # the Molecular Integrals page
    "optimization_cycles": 10,
    "scf_iterations": 50,
    "embedding_iterations": 100,       # FDE / sDFT max iterations
    "freeze_and_thaw_cycles": 6,
    "pubchem_atoms": 400,
    "calculations_at_once": 3,         # of all visitors together; one at the size limit takes up to 0.5 GB of the 2.7 GB
}
# Upper ends of sliders, which need one even when running locally.
CUBE_RESOLUTION_MAX = {"hosted": 50, "local": 120}
XC_POINTS = {"hosted": [250, 500, 1000, 2000, 4000],
             "local": [250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]}
LOCAL_OPTIMIZATION_CYCLES = 100        # the default for "Max cycles" when running locally
# The functional and basis set the Home page starts with: quick ones on the hosted app's single core.
DEFAULT_METHOD = {"hosted": ("LDA", "sto-3g"), "local": ("B3LYP", "def2-TZVP")}
INSTALL_COMMAND = "pip install pyfock-gui"  # the GUI for the user's own computer


@functools.lru_cache(maxsize=None)
def _detected_hosted():
    # Community Cloud checks apps out under /mount/src and runs them as adminuser (formerly appuser).
    if Path(__file__).resolve().parts[1:3] == ("mount", "src"):
        return True
    if Path.home().name in ("adminuser", "appuser"):
        return True
    # Settings Community Cloud forces on every app, against the local defaults
    # (docs.streamlit.io/deploy/streamlit-community-cloud/status).
    try:
        import streamlit as st
        return (st.get_option("server.enableXsrfProtection") is False
                and str(st.get_option("client.showErrorDetails")).lower() in ("false", "none"))
    except Exception:
        return False


def hosted():
    mode = os.environ.get("PYFOCK_GUI_MODE", "").strip().lower()
    if mode in ("hosted", "cloud"):
        return True
    if mode == "local":
        return False
    return _detected_hosted()


def mode():
    return "hosted" if hosted() else "local"


def limit(name):
    """The hosted app's limit, or None (no limit) when running locally."""
    return HOSTED_LIMITS[name] if hosted() else None


def max_cores():
    """Cores PyFock may use here: Numba cannot run more threads than it started with."""
    threads = os.environ.get("NUMBA_NUM_THREADS")
    return max(1, int(threads) if threads and threads.isdigit() else (os.cpu_count() or 1))


def default_cores():
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None
    return max(1, min(physical or max_cores(), max_cores()))


def cores(hosted_cores=1):
    """CPU cores for a calculation: the sidebar's choice locally, hosted_cores on the hosted app."""
    if hosted():
        return hosted_cores
    import streamlit as st
    return max(1, min(int(st.session_state.get("gui_ncores", default_cores())), max_cores()))


def check_size(count, name="basis_functions", what="basis functions"):
    """Raise ValueError when count is over the hosted app's limit (never when running locally)."""
    cap = limit(name)
    if cap is not None and count > cap:
        raise ValueError(f"This system has {count} {what}; the hosted app allows {cap}. Use a smaller molecule or "
                         f"basis set, or run the GUI on your own computer ({INSTALL_COMMAND}), where there is no limit.")
