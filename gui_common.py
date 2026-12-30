import base64
import functools
import html
import re
from pathlib import Path

import streamlit as st

import shared_server

REQUIRED_PYFOCK = "0.3.1"  # the oldest PyFock that has everything the GUI uses
WEBSITE_URL = "https://pyfock.bragitoff.com"
DOCS_URL = "https://pyfock-docs.bragitoff.com"

PYFOCK_PAPER_TITLE = "PyFock: A Just-In-Time Compiled Gaussian Basis DFT Python Code for CPU and GPU Architectures"
PYFOCK_PAPER_AUTHORS = "Manas Sharma and Marek Sierka"
PYFOCK_PAPER_DATE = "August 2026"
CHEMRXIV_DOI = "https://doi.org/10.1021/acs.jpca.6c03727"
CHEMRXIV_URL = f"https://pubs.acs.org/jpcafh/article/doi/10.1021/acs.jpca.6c03727/5298372/PyFock-A-Just-In-Time-Compiled-Gaussian-Basis-DFT"


PYFOCK_ICON = Path(__file__).resolve().parent / "logo_pyfock_icon.png"  # the image part of the logo
PYFOCK_LOGO = Path(__file__).resolve().parent / "logo_crysx_pyfock_dark_mode_landscape_transparent.png"
LOGO_TEXT_LIGHT_THEME = "#04214e"  # navy of the "PyFock" lettering in the square brand logo
LOGO_TEXT_MASK = Path(__file__).resolve().parent / "logo_pyfock_text_mask.png"


@functools.lru_cache(maxsize=1)
def _logo_text_mask_uri():
    return "data:image/png;base64," + base64.b64encode(LOGO_TEXT_MASK.read_bytes()).decode("ascii")


@functools.lru_cache(maxsize=1)
def _icon_uri():
    return "data:image/png;base64," + base64.b64encode(PYFOCK_ICON.read_bytes()).decode("ascii")


def page_title(title):
    """A page heading with the PyFock logo's image in front instead of an emoji."""
    st.markdown(
        f"""
        <style>
          .pf-title {{ display: flex; align-items: center; gap: 0.65rem; margin: 0; padding: 0.25rem 0 0.4rem 0; }}
          .pf-title img {{ height: 2.7rem; width: auto; flex: 0 0 auto; }}
          @media (max-width: 640px) {{ .pf-title img {{ height: 2.1rem; }} }}
        </style>
        <h1 class="pf-title"><img src="{_icon_uri()}" alt="">{html.escape(title)}</h1>
        """,
        unsafe_allow_html=True,
    )


def set_logo_text_color_css():
    """Repaint the logo's white "PyFock" lettering navy when the theme is light.

    The logo image has white lettering for dark backgrounds. A mask of just the lettering
    is laid over it and filled with light-dark(navy, white): Streamlit sets the sidebar's
    and header's color-scheme from their background, so the colour follows the theme,
    including live theme switches. Browsers without light-dark() keep the white lettering.
    """
    mask = _logo_text_mask_uri()
    st.markdown(
        f"""
        <style>
            [data-testid="stLogoLink"] {{ position: relative; display: block; width: fit-content; line-height: 0; }}
            [data-testid="stLogoLink"] img {{ display: block; margin: 4px 8px 4px 0 !important; }}
            /* A little larger than Streamlit's "large" logo in the sidebar. */
            [data-testid="stSidebarHeader"] [data-testid="stLogoLink"] img {{ height: 2.55rem !important; max-width: 15rem; }}
            [data-testid="stLogoLink"]::after {{
                content: ""; position: absolute; inset: 4px 8px 4px 0; pointer-events: none;
                background-color: #ffffff;
                background-color: light-dark({LOGO_TEXT_LIGHT_THEME}, #ffffff);
                -webkit-mask-image: url("{mask}"); mask-image: url("{mask}");
                -webkit-mask-size: 100% 100%; mask-size: 100% 100%;
                -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


BACKGROUND_VIDEO_OPACITY = 0.04  # barely visible; it was 0.12
MOBILE_BROWSER_TOKENS = ("iPhone", "iPad", "iPod", "Android")


def set_background_video_css():
    st.markdown(
        f"""
        <style>
            #myVideo {{
                position: fixed;
                right: 0;
                bottom: 0;
                min-width: 100%;
                min-height: 100%;
                opacity: {BACKGROUND_VIDEO_OPACITY};
                pointer-events: none;
            }}
            /* Never on phones and tablets (it misbehaves on iOS/iPadOS); this also
               catches iPads whose Safari reports a desktop user agent. */
            @media (hover: none) and (pointer: coarse) {{
                #myVideo {{ display: none; }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def embed_background_video():
    video_link = "https://raw.githubusercontent.com/manassharma07/Website_Files_for_PyFock/main/background_video_pyfock.mp4"
    st.sidebar.markdown(
        f"""
        <video autoplay muted loop playsinline disablepictureinpicture id="myVideo" aria-hidden="true">
            <source src="{video_link}" type="video/mp4">
        </video>
        """,
        unsafe_allow_html=True,
    )


def _is_mobile_browser():
    try:
        user_agent = st.context.headers.get("User-Agent", "")
    except Exception:
        return False
    return any(token in user_agent for token in MOBILE_BROWSER_TOKENS)


def _remember_background_video_choice():
    st.session_state.show_background_video = st.session_state._background_video_toggle


def render_background_video_toggle():
    # The toggle's own state is dropped when switching pages, so the choice lives in
    # show_background_video and is copied into the widget on every run.
    st.session_state._background_video_toggle = st.session_state.show_background_video
    st.sidebar.toggle(
        "Background video",
        key="_background_video_toggle",
        on_change=_remember_background_video_choice,
        help="A faint animation behind the app. Never shown on phones and tablets.",
    )


def _version(text):
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def require_pyfock():
    """Stop the page with one clear message when the installed PyFock is older than the GUI needs."""
    import pyfock
    if _version(pyfock.__version__) >= _version(REQUIRED_PYFOCK):
        return
    import deployment
    st.error(f"The PyFock GUI needs PyFock {REQUIRED_PYFOCK} or newer, but PyFock {pyfock.__version__} is installed.",
             icon=":material/update:")
    if deployment.hosted():
        st.markdown("This server is still being updated. If this message stays, the app has to be rebooted.")
    else:
        st.markdown("Update it in the Python environment that runs the GUI, then start the GUI again:")
        st.code(f'pip install -U "pyfock>={REQUIRED_PYFOCK}"', language="bash")
    st.stop()


def render_project_links():
    """The main website and the documentation, at the top of the sidebar of every page."""
    website, docs = st.sidebar.columns(2)
    website.link_button("Website", WEBSITE_URL, icon=":material/language:", use_container_width=True,
                        help="PyFock's main website: pyfock.bragitoff.com")
    docs.link_button("Docs", DOCS_URL, icon=":material/menu_book:", use_container_width=True,
                     help="PyFock's documentation: guides, examples and the API")


def _remember_cores():
    st.session_state.gui_ncores = st.session_state._gui_ncores_slider


def render_local_settings():
    """Running on your own computer: choose the CPU cores; the hosted app's limits are off."""
    import deployment
    if deployment.hosted():
        return
    if "gui_ncores" not in st.session_state:
        st.session_state.gui_ncores = deployment.default_cores()
    # Like the video toggle, the slider's own state is dropped when switching pages.
    st.session_state._gui_ncores_slider = min(int(st.session_state.gui_ncores), deployment.max_cores())
    st.sidebar.markdown("### :material/computer: Running locally")
    if deployment.max_cores() > 1:
        st.sidebar.slider(
            "CPU cores", 1, deployment.max_cores(), key="_gui_ncores_slider", on_change=_remember_cores,
            help="Cores PyFock uses for every calculation on every page. The default is this machine's physical "
                 "cores. The downloadable scripts use the same number.",
        )
    st.sidebar.caption("The hosted app's limits on system size, SCF iterations and optimization cycles are off, so "
                       "large calculations can take long and use a lot of memory.")
    import local_mode
    local_mode.sidebar()  # the calculation queue, the editor for text files, and the close-tab warning
    st.sidebar.markdown("---")


def render_install_note():
    """On the hosted app: how to get the GUI onto your own computer."""
    import deployment
    if not deployment.hosted():
        return
    st.sidebar.markdown("### :material/install_desktop: Run it on your computer")
    st.sidebar.code(f"{deployment.INSTALL_COMMAND}\npyfock-gui", language="bash")
    st.sidebar.caption("Needs Python 3.11 or newer; the second command starts the GUI. There it has no limits on system size, "
                       "SCF iterations or optimization cycles, can use all your CPU cores and saves your calculations in projects.")
    st.sidebar.markdown("---")


def calculation_turn(area, first=False):
    """This visitor's turn to calculate (shared_server.Turn), with a message in area while others calculate.
    Locally there is no limit."""
    import deployment
    at_once, message = deployment.limit("calculations_at_once"), []

    def waiting(place):
        if not message:
            message.append(area.empty())
        if place == 0:
            message[0].empty()
            return
        ahead = "You are **next in line**" if place == 1 else f"You are **number {place} in line**"
        message[0].info(f"{ahead}. This server runs {at_once} calculations at a time, and yours starts by itself. Please keep this page open; "
                        "changing a setting cancels the calculation.", icon=":material/hourglass_top:")

    ticket = st.session_state.setdefault("calculation_ticket", shared_server.Ticket())
    return shared_server.Turn(at_once, ticket, waiting, first=first)


def render_sidebar():
    if "show_background_video" not in st.session_state:
        st.session_state.show_background_video = not _is_mobile_browser()
    if st.session_state.show_background_video:
        set_background_video_css()
        embed_background_video()

    st.logo(
        str(PYFOCK_LOGO),
        size="large",
        link="https://github.com/manassharma07/pyfock",
    )
    set_logo_text_color_css()
    render_project_links()
    require_pyfock()
    render_local_settings()
    render_install_note()

    st.sidebar.markdown("### About PyFock")
    st.sidebar.markdown(
        """
**Pure Python DFT** with performance matching C++ codes!

**Key Advantages:**
- 100% Pure Python (including molecular integrals and XC evaluation)
- Numba JIT acceleration
- GPU support (CUDA via CuPy)
- Near-quadratic scaling (~O(N²))
- Accuracy matching PySCF (<10⁻⁷ Ha)
- Windows/Linux/MacOS compatible
- Easy pip installation
"""
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown("### GUI Features")
    st.sidebar.markdown(
        """
* Run DFT in your browser
* Radicals, triplets and ions, with their spin density
* Atomic charges: Mulliken, Löwdin and Bader
* Bonds and lone pairs from localized orbitals
* Optimize geometries and replay the trajectory
* Import molecules from PubChem, edit them in 3D
* D3 dispersion, GPU-ready input scripts
* Frozen-density embedding and subsystem DFT
* Visualize HOMO, LUMO, density
* Download cube files, trajectories & scripts
* Interactive 3D visualization
* Calculate molecular integrals
* No installation required!
"""
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown("### 🔗 Links & Resources")
    st.sidebar.markdown(
        f"""
[![Website](https://img.shields.io/badge/Website-pyfock.bragitoff.com-purple)]({WEBSITE_URL})
[![Docs](https://img.shields.io/badge/Documentation-Read-green?logo=readthedocs)]({DOCS_URL})
[![GitHub (PyFock)](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/manassharma07/PyFock)
[![GitHub (PyFock GUI)](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/manassharma07/PyFock-GUI)
[![PyPI](https://img.shields.io/badge/PyPI-Package-orange?logo=pypi)](https://pypi.org/project/pyfock/)
[![Journal Article](https://img.shields.io/badge/J.%20Phys.%20Chem.%20A-Published-blue)]({CHEMRXIV_URL})

📄 **Journal Article:**
**{PYFOCK_PAPER_TITLE}**
{PYFOCK_PAPER_AUTHORS}, *The Journal of Physical Chemistry A*, {PYFOCK_PAPER_DATE}.

🔗 **DOI:** [{CHEMRXIV_DOI}]({CHEMRXIV_DOI})

👨‍💻 **Developer:** [Manas Sharma](https://www.linkedin.com/in/manassharma07)

⭐ **Star the repo** if you find it useful!
"""
    )

    st.sidebar.markdown("---")

    with st.sidebar.expander("📦 Installation Instructions for PyFock"):
        st.code(
            """
# Install PyFock
pip install pyfock

# Optional: GPU support
pip install cupy-cuda12x   # choose version appropriate for your CUDA setup

# Optional: LibXC — required for more DFT functionals
# For Python < 3.10:
# Install system LibXC and then install pylibxc2 via pip
sudo apt-get install libxc-dev     # Ubuntu/Debian
pip install pylibxc2

# For Python >= 3.10:
# pip wheels for pylibxc2 may be unavailable
# Use conda-forge instead (recommended)
conda install -c conda-forge pylibxc -y
""",
            language="bash",
        )

    st.sidebar.markdown("---")

    with st.sidebar.expander("⚡ Performance Highlights"):
        st.markdown(
            """
**CPU Performance:**
- Upto 2x faster than PySCF
- Good scaling up to 32 cores
- ~O(N²) scaling with basis functions
- Suitable for large systems (upto ~20,000 basis functions)

**GPU Acceleration:**
- Up to **24× speedup** on A100 GPU vs 4-core CPU
- Single A100 GPU handles ~4000 basis functions
- Consumer GPUs (RTX series) supported
"""
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("*Pure Python • Numba JIT • GPU Ready*")
    render_background_video_toggle()
    import numba_kernel_cache
    if numba_kernel_cache.ACTIVE:
        st.sidebar.caption("⚡ Precompiled Numba kernels loaded")
    else:
        st.sidebar.caption(f"Numba kernels compile on first use ({numba_kernel_cache.STATUS})")
