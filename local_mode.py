"""The GUI on your own computer: projects, the calculation queue, its files, and the close-tab warning.

Used by the pages only when deployment.hosted() is False. Projects and runs are stored by
projects.py; calculations run through the queue in jobs.py. Here is what the pages show of them:

  * the open project (the last one used, or "Scratch"), and creating and opening projects;
  * the saved runs as the page's results: a run is shown while the page's structure and settings
    are those it was computed with, so changing them back brings the earlier results back;
  * progress of queued and running calculations, which refreshes by itself and reloads the page
    when they finish;
  * files: structures (.xyz, .extxyz) and cube files open in the GUI's own 3D viewer; text files
    (.py, .txt, .json, .csv) open in this computer's editor or spreadsheet program.
"""
import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import streamlit as st

import analysis
import deployment
import jobs
import open_shell
import projects

VIEWABLE = {".xyz", ".extxyz", ".cube"}
EDIT_SUFFIXES = {".py", ".txt", ".log", ".json", ".md"}     # opened in a text editor, never run
OPENABLE = EDIT_SUFFIXES | {".csv"}                          # .csv opens in the spreadsheet program
HIDDEN_FILES = {projects.RUN_FILE}
ACTIVE = ("queued", "running")
UNSUCCESSFUL = ("failed", "interrupted", "cancelled")
PROGRESS_REFRESH_S = 2
MAX_PREVIEW_CHARS = 200_000


# ---------------------------------------------------------------- this computer
def client_is_local():
    """Whether the browser runs on this computer. Opening files in programs here and showing them
    in the file manager make sense only then (not for a browser elsewhere on the network)."""
    try:
        address = st.context.ip_address
    except Exception:
        address = None
    if address:
        return address in ("127.0.0.1", "::1", "localhost") or address.startswith("127.") or address == "::ffff:127.0.0.1"
    try:
        host = (st.context.headers.get("Host") or "").strip()
    except Exception:
        host = ""
    if not host:
        return True  # no request at all (the test harness)
    if host.startswith("["):  # [::1]:8501
        host = host[1:].split("]", 1)[0]
    elif host.count(":") == 1:  # localhost:8501
        host = host.split(":", 1)[0]
    return host in ("localhost", "127.0.0.1", "::1")


def file_manager_name():
    return {"darwin": "Finder", "win32": "File Explorer"}.get(sys.platform, "the file manager")


def _launch(arguments):
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "close_fds": True}
    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        options["start_new_session"] = True
    subprocess.Popen(arguments, **options)


def vscode():
    return shutil.which("code")


def _inside_projects(path):
    path = Path(path).resolve()
    roots = [projects.projects_root().expanduser().resolve()]
    if st.session_state.get("lm_project"):
        roots.append(Path(st.session_state.lm_project).resolve())
    return any(path == root or root in path.parents for root in roots)


def open_file(path):
    """Open a file in this computer's program for it: text files in a text editor (or VS Code when
    chosen), spreadsheets in the spreadsheet program. A Python script is opened, never run."""
    path = Path(path).resolve()
    if not client_is_local() or not _inside_projects(path):
        raise PermissionError("Files can only be opened from a browser on this computer, and only inside the projects folder.")
    if not path.exists():
        raise FileNotFoundError(f"{path.name} does not exist (any more).")
    suffix = path.suffix.lower()
    code = vscode()
    if projects.load_settings().get("editor") == "vscode" and code and suffix in EDIT_SUFFIXES:
        _launch([code, str(path)])
    elif sys.platform == "win32":
        if suffix in EDIT_SUFFIXES:  # "open" would run a .py file with Python; "edit" opens it in an editor
            try:
                os.startfile(str(path), "edit")
            except OSError:
                _launch(["notepad.exe", str(path)])
        else:
            os.startfile(str(path))
    elif sys.platform == "darwin":
        if suffix in EDIT_SUFFIXES:  # -t: the default text editor; "open" may run a .py with Python Launcher
            _launch(["open", "-t", str(path)])
        elif subprocess.run(["open", str(path)], capture_output=True).returncode != 0:
            _launch(["open", "-t", str(path)])  # no program for this type: read it as text
    else:
        opener = shutil.which("xdg-open")
        if opener is None:
            raise OSError("No program to open files was found (install xdg-utils).")
        _launch([opener, str(path)])


def reveal(path):
    """Show a file (selected) or a folder in Finder, File Explorer or the file manager."""
    path = Path(path).resolve()
    if not client_is_local() or not _inside_projects(path):
        raise PermissionError("Folders can only be shown from a browser on this computer, and only inside the projects folder.")
    if sys.platform == "darwin":
        _launch(["open", "-R", str(path)] if path.is_file() else ["open", str(path)])
    elif sys.platform == "win32":
        if path.is_file():
            _launch(["explorer", f"/select,{path}"])
        else:
            os.startfile(str(path))
    else:
        opener = shutil.which("xdg-open")
        if opener is None:
            raise OSError("No file manager was found (install xdg-utils).")
        _launch([opener, str(path if path.is_dir() else path.parent)])


def _file_action(action, path):
    try:
        action(path)
    except Exception as exc:
        st.session_state.lm_file_message = str(exc)


def show_file_message():
    message = st.session_state.pop("lm_file_message", None)
    if message:
        st.error(message, icon=":material/error:")


# ---------------------------------------------------------------- the open project
def project():
    """The open project. On first use: the project used last, else "Scratch" in the projects folder."""
    path = st.session_state.get("lm_project")
    if path:
        try:
            return projects.Project(path)
        except projects.ProjectError as exc:
            st.session_state.lm_project_message = ("error", f"{exc} Opened another project instead.")
    chosen = None
    last = projects.load_settings().get("last_project")
    if last and projects.is_project(last):
        with contextlib.suppress(projects.ProjectError):
            chosen = projects.Project(last)
    if chosen is None:
        chosen = projects.open_or_create(projects.projects_root(), projects.SCRATCH)
    _switch_to(chosen)
    return chosen


def _switch_to(chosen):
    st.session_state.lm_project = str(chosen.path)
    st.session_state.lm_fresh_open = True  # the page applies the project's saved settings and structure
    for key in ("lm_selected", "lm_opt_run", "lm_focus", "lm_watch", "lm_active_seen", "lm_saved_state", "ds_duplicate"):
        st.session_state.pop(key, None)
    with contextlib.suppress(Exception):
        projects.remember(chosen)


def open_project(path):
    try:
        chosen = projects.Project(path)
    except projects.ProjectError as exc:
        st.session_state.lm_project_message = ("error", str(exc))
        return
    _switch_to(chosen)
    st.session_state.lm_project_message = ("success", f"Opened “{chosen.name}”.")


def _create_project():
    try:
        chosen = projects.create_project(projects.projects_root(), st.session_state.get("lm_new_name", ""))
    except projects.ProjectError as exc:
        st.session_state.lm_project_message = ("error", str(exc))
        return
    # A new project starts with the structure and settings on the page now.
    with contextlib.suppress(Exception):
        chosen.save_state(_page_state())
    _switch_to(chosen)
    st.session_state.lm_new_name = ""
    st.session_state.lm_project_message = ("success", f"Created “{chosen.name}” in {chosen.path.parent}.")


def _open_typed_path():
    typed = (st.session_state.get("lm_open_path") or "").strip().strip('"')
    if not typed:
        st.session_state.lm_project_message = ("error", "Enter the path of a project folder.")
        return
    open_project(Path(typed).expanduser())


def _set_projects_root():
    typed = (st.session_state.get("lm_root_input") or "").strip().strip('"')
    if not typed:
        return
    root = Path(typed).expanduser()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        st.session_state.lm_project_message = ("error", f"Could not use {root}: {exc.strerror or exc}")
        return
    projects.update_settings(projects_root=str(root.resolve()))
    st.session_state.lm_project_message = ("success", f"New projects will be made in {root.resolve()}.")


def _page_state(prefix="ds_"):
    state = {}
    for key, value in st.session_state.items():
        if key.startswith("_keep_" + prefix) and isinstance(value, (str, int, float, bool, list, type(None))):
            state[key[len("_keep_"):]] = value
    return state


def apply_page_state(state, prefix="ds_"):
    """Make a project's saved settings and structure the page's (call before any widget is drawn)."""
    for key in [k for k in st.session_state if k.startswith("_keep_" + prefix)]:
        del st.session_state[key]
    for key, value in (state or {}).items():
        if key.startswith(prefix):
            st.session_state["_keep_" + key] = value
    for key in ("ds_result", "ds_opt", "ds_error", "ds_pending", "ds_history", "ds_notice", "ds_pubchem_msg"):
        st.session_state.pop(key, None)
    st.session_state.lm_saved_state = _page_state(prefix)


def save_page_state(current, prefix="ds_"):
    """Keep the page's settings and structure in the project (when they changed)."""
    state = _page_state(prefix)
    if state != st.session_state.get("lm_saved_state"):
        with contextlib.suppress(Exception):
            current.save_state(state)
            st.session_state.lm_saved_state = state


def project_bar(current, runs):
    """The open project and the menu to create, open and find projects."""
    message = st.session_state.pop("lm_project_message", None)
    left, right = st.columns([3, 1.3], vertical_alignment="center")
    count = len(runs)
    # No HTML in this markdown: with unsafe_allow_html, Streamlit 1.45 shows ":material/…:" as plain text.
    left.markdown(f":material/folder_open: Project **{current.name}** · {count} run{'s' if count != 1 else ''}")
    left.caption(str(current.path))
    root = projects.projects_root()
    with right.popover("Projects", icon=":material/folder:", use_container_width=True):
        new_tab, open_tab, folder_tab = st.tabs(["New", "Open", "Folder"])
        with new_tab:
            st.text_input("Project name", key="lm_new_name", placeholder="e.g. Caffeine conformers", max_chars=projects.MAX_NAME_LENGTH,
                          help="The project becomes a folder of this name in the projects folder. It starts with the "
                               "molecule and settings on the page now.")
            st.button("Create project", icon=":material/create_new_folder:", type="primary", use_container_width=True,
                      on_click=_create_project)
            st.caption(f"In {root}")
        with open_tab:
            listed = projects.list_projects(root)
            recent = [p for p in projects.load_settings().get("recent", [])
                      if projects.is_project(p) and all(Path(p).resolve() != Path(q["path"]).resolve() for q in listed)]
            choices = [p["path"] for p in listed] + recent
            labels = {p["path"]: f"{p['name']} · {p['runs']} run{'s' if p['runs'] != 1 else ''} · {p['modified'][:16].replace('T', ' ')}"
                      for p in listed}
            labels.update({p: f"{Path(p).name} · {Path(p).parent}" for p in recent})
            if choices:
                st.selectbox("Project", choices, key="lm_open_choice", format_func=lambda p: labels.get(p, p),
                             index=choices.index(str(current.path)) if str(current.path) in choices else 0)
                st.button("Open", icon=":material/folder_open:", type="primary", use_container_width=True,
                          on_click=lambda: open_project(st.session_state.lm_open_choice))
            else:
                st.caption("No projects yet.")
            st.text_input("Or a project folder anywhere", key="lm_open_path", placeholder=str(root / "My project"),
                          help="The full path of a folder that holds a project.json, for example one copied from another computer.")
            st.button("Open folder", icon=":material/drive_folder_upload:", use_container_width=True, on_click=_open_typed_path)
        with folder_tab:
            st.caption("New projects are made in")
            st.code(str(root), language=None)
            st.text_input("Projects folder", key="lm_root_input", placeholder=str(root),
                          help="Projects already made stay where they are; open them from the Open tab.")
            st.button("Use this folder", icon=":material/folder_managed:", use_container_width=True, on_click=_set_projects_root)
            if client_is_local():
                st.button(f"Show project in {file_manager_name()}", icon=":material/folder_open:", use_container_width=True,
                          key="lm_reveal_project_bar", on_click=_file_action, args=(reveal, str(current.path)))
    if message:
        kind, text = message
        (st.success if kind == "success" else st.error)(text)
    show_file_message()


# ---------------------------------------------------------------- runs as results
@st.cache_resource(max_entries=24, show_spinner=False)
def _cached_text(path, mtime_ns, size):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def read_text(path, limit=None):
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return ""
    if limit is not None and stat.st_size > limit:
        with open(path, "rb") as handle:
            handle.seek(-limit, os.SEEK_END)
            return "[Earlier output omitted]\n" + handle.read().decode("utf-8", errors="replace")
    return _cached_text(str(path), stat.st_mtime_ns, stat.st_size)


class CubeFiles(dict):
    """(orbital, resolution) → path of a cube file; looking one up reads its text."""

    def __getitem__(self, key):
        return read_text(dict.__getitem__(self, key))

    def path(self, key):
        return dict.__getitem__(self, key)


def pick_runs(runs, fp_scf, fp_opt, selected=None):
    """For the page's structure and settings: the run to show (the selected one, else the latest
    finished), runs still queued or running, and the latest run if it failed or was stopped."""
    def matches(run):
        return (run.get("scf_fingerprint") == fp_scf
                or run.get("fingerprint") == (fp_opt if run.get("kind") == "optimize" else fp_scf))
    related = [r for r in runs if fp_scf and matches(r)]
    done = [r for r in related if r.get("state") == "done" and r.get("scf_fingerprint") == fp_scf]
    shown = next((r for r in done if r.get("number") == selected), done[-1] if done else None)
    active = [r for r in related if r.get("state") in ACTIVE]
    last = related[-1] if related else None
    failed = last if last is not None and last.get("state") in UNSUCCESSFUL else None
    return shown, active, failed


def duplicates(runs, kind, fp_scf, fp_opt):
    """Earlier runs (finished, running or queued) of exactly this calculation."""
    keep = ("done",) + ACTIVE
    if kind == "optimize":
        return [r for r in runs if r.get("kind") == "optimize" and r.get("fingerprint") == fp_opt and r.get("state") in keep]
    return [r for r in runs if r.get("scf_fingerprint") == fp_scf and r.get("state") in keep]


def saved_record(run):
    record = projects.read_json(Path(run["path"]) / "results.json") if run else None
    return record if isinstance(record, dict) else None


def saved_result(run):
    """A finished run's results, shaped like the result of an SCF in this session."""
    record = saved_record(run)
    if record is None:
        return None
    components = record.get("energy_components_Ha", {})
    dft = SimpleNamespace(
        converged=record["converged"], niter=record["iterations"], sao=record.get("sao", True),
        **vars(open_shell.from_record(record)),  # orbitals, and what a spin-polarized run knows about its spin
        scf_energies=record["scf_energies_Ha"], Kinetic_energy=components.get("kinetic"), Nuc_energy=components.get("nuclear_electron"),
        J_energy=components.get("coulomb"), XC_energy=components.get("exchange_correlation"),
        Nuclear_repulsion_energy=components.get("nuclear_repulsion"), Exx_energy=components.get("exact_exchange", 0.0),
        ECP_energy=components.get("ecp", 0.0), NLC_energy=components.get("nonlocal_correlation", 0.0),
    )
    folder = Path(run["path"])
    cubes, order = CubeFiles(), []
    for cube in record.get("cubes", []):
        key = (cube["orbital"], int(cube["resolution"]))
        if (folder / cube["file"]).is_file():
            cubes[key] = folder / cube["file"]
            order.append(key)
    focus = (st.session_state.get("lm_focus") or {}).get(run["id"])
    if focus is None or tuple(focus) not in cubes:
        focus = list(order[-1]) if order else None
    forces = record.get("forces_Ha_per_Bohr")
    dipole = record.get("dipole_au")
    return dict(
        settings=record["settings"], dft=dft, mol=None, basis=SimpleNamespace(bfs_nao=record["basis_functions"]),
        energy=record["total_energy_Ha"], dmat=None, elapsed=record["wall_time_s"], actions=record.get("actions", []),
        cubes=cubes, cube_order=order, focus=focus, forces=None if forces is None else np.asarray(forces, dtype=float),
        dipole=None if dipole is None else np.asarray(dipole, dtype=float), comparison=record.get("pyscf_reference"),
        log=None, dispersion_energy=record.get("dispersion_energy_Ha", 0.0), ran_on_gpu=record.get("ran_on_gpu", False),
        gpu_requested=record.get("gpu_requested", False), errors=record.get("errors", []), run=run, path=folder,
        pyfock_version=record.get("pyfock_version"),
        charges=record.get("atomic_charges") or {}, localized=record.get("localized_orbitals") or {},  # not in runs of before
    )


def saved_optimization(run_path):
    """A run's geometry optimization, shaped like one done in this session (or None)."""
    if not run_path:
        return None
    folder = Path(run_path) / "optimization"
    data = projects.read_json(folder / "optimization.json")
    if not isinstance(data, dict):
        return None
    data["frames"] = [{"positions": np.asarray(f["positions"], dtype=float), "energy_ev": f["energy_ev"],
                       "forces_ev": np.asarray(f["forces_ev"], dtype=float)} for f in data["frames"]]
    data["optimizer_log"] = read_text(folder / "optimizer_log.txt", limit=MAX_PREVIEW_CHARS)
    data["pyfock_log"] = read_text(folder / "output.txt", limit=MAX_PREVIEW_CHARS)
    data["path"] = folder
    data["run_path"] = str(run_path)
    return data


def set_focus(run_id, key):
    st.session_state.setdefault("lm_focus", {})[run_id] = list(key)


# ---------------------------------------------------------------- starting calculations
def start_run(current, kind, settings, tasks, use_gpu, optimizer=None, start_choice="Custom"):
    """Make a new run folder and queue its calculation; return the run's record."""
    record = current.new_run(kind, settings, optimizer=optimizer)
    spec = {"settings": {k: v for k, v in settings.items() if k != "use_gpu"}, "tasks": tasks, "use_gpu": bool(use_gpu),
            "start_choice": start_choice}
    if optimizer:
        spec["optimizer"] = optimizer
    label = f"Run {record['number']} · {record['title']}"
    job_id = jobs.submit(record["path"], kind, spec, label, current.name)
    projects.update_run(record["path"], job=job_id)
    watch(job_id, record["path"])
    return projects.read_run(record["path"])


def missing_tasks(record, tasks):
    """The tasks a saved run does not have yet (an existing cube is shown instead of made again)."""
    missing = []
    homo, lumo = record.get("homo_index"), record.get("lumo_index")
    have = {(c["orbital"], int(c["resolution"])) for c in record.get("cubes", [])}
    for task in tasks:
        kind = task["kind"]
        if kind == "cube":
            if task.get("orbital") == open_shell.SPIN_DENSITY and not record.get("spin"):
                continue  # a closed shell has none
            if (task.get("orbital"), int(task["resolution"])) not in have:
                missing.append(task)
        elif kind == "homo_lumo":
            if homo is not None and not {(homo, int(task["resolution"])), (lumo, int(task["resolution"]))} <= have:
                missing.append(task)
        elif kind == "forces" and record.get("forces_Ha_per_Bohr") is None:
            missing.append(task)
        elif kind == "dipole" and record.get("dipole_au") is None:
            missing.append(task)
        elif kind == "comparison" and record.get("pyscf_reference") is None:
            missing.append(task)
        elif kind == "charges" and task["method"] not in (record.get("atomic_charges") or {}):
            missing.append(task)
        elif kind == "localize" and analysis.scheme_key(task["scheme"], task.get("cores")) not in (record.get("localized_orbitals") or {}):
            missing.append(task)
    return missing


def add_properties(current, run, tasks, use_gpu, ncores):
    label = f"Run {run['number']} · {', '.join(_task_names(tasks))}"
    job_id = jobs.submit(run["path"], "properties", {"tasks": tasks, "use_gpu": bool(use_gpu), "ncores": int(ncores)},
                         label, current.name)
    watch(job_id, run["path"])
    return job_id


def _task_names(tasks):
    names = {"forces": "forces", "dipole": "dipole", "comparison": "PySCF check", "homo_lumo": "HOMO & LUMO"}
    out = []
    methods = [analysis.CHARGE_METHODS[task["method"]] for task in tasks if task["kind"] == "charges"]
    if methods:
        out.append(f"{', '.join(methods)} charges")
    localized = [task for task in tasks if task["kind"] == "cube" and analysis.is_localized(task.get("orbital"))]
    if len(localized) > 3:
        out.append(f"{len(localized)} localized orbitals")
    for task in tasks:
        if task["kind"] == "charges" or (len(localized) > 3 and task in localized):
            continue
        if task["kind"] == "localize":
            out.append(f"{analysis.key_name(analysis.scheme_key(task['scheme'], task.get('cores')))} orbitals")
        elif task["kind"] == "cube":
            orbital = task.get("orbital")
            out.append({None: "density", open_shell.SPIN_DENSITY: "spin density"}.get(orbital) or open_shell.subject_name(orbital))
        else:
            out.append(names.get(task["kind"], task["kind"]))
    return out


def watch(job_id, run_path):
    st.session_state.setdefault("lm_watch", {})[job_id] = str(run_path)


def queue_text(run_path, job_id):
    """Where a job just submitted stands, in a few words."""
    state = job_state(run_path, job_id)
    if state == "queued":  # its process may have started without having said so yet
        row = next((row for row in jobs.overview() if row.get("job_id") == job_id), {})
        if row.get("state") == "running":
            return "started"
        return f"is waiting in the queue (number {row['position']})" if row.get("position") else "is waiting in the queue"
    return {"running": "started", "done": "finished", "failed": "failed", "cancelled": "was cancelled"}.get(state, "was queued")


def job_state(run_path, job_id):
    job = jobs.read_job(run_path, job_id) or {}
    return job.get("state")


# ---------------------------------------------------------------- progress of calculations
def _elapsed_text(started):
    from datetime import datetime
    try:
        seconds = (datetime.now().astimezone() - datetime.fromisoformat(started)).total_seconds()
    except Exception:
        return ""
    minutes, seconds = divmod(int(max(seconds, 0)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def strip_ansi(text):
    import re
    return re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])").sub("", text or "")


def _progress_of(run, queue_rows):
    """One active run: its state line, its jobs still to come, and what it has printed so far."""
    folder = Path(run["path"])
    active_jobs = [j for j in jobs.jobs_of_run(folder) if j.get("state") in ACTIVE]
    running = next((j for j in active_jobs if j.get("state") == "running"), None)
    st.markdown(f"**Run {run['number']}** · {run.get('title', '')}")
    if running is None:
        positions = [row.get("position") for row in queue_rows if row.get("run_dir") == str(folder) and row.get("state") == "queued"]
        where = f"number {positions[0]} in the queue" if positions and positions[0] else "in the queue"
        limit = jobs.max_parallel()
        st.caption(f":material/hourglass_top: Waiting, {where}: {limit} calculation{'s' if limit > 1 else ''} run at a time "
                   "(change this in the sidebar).")
    else:
        st.caption(f":material/progress_activity: Running for {_elapsed_text(running.get('started'))}"
                   + (f" · {running['label'].split(' · ', 1)[-1]}" if running.get("kind") == "properties" else ""))
    progress = projects.read_json(folder / "optimization" / "progress.json")
    if isinstance(progress, dict) and progress.get("records") and not (folder / "results.json").exists():
        last = progress["records"][-1]
        cycles = int(progress.get("max_cycles") or 1)
        st.progress(min(int(last["Cycle"]) / cycles, 1.0),
                    text=f"Cycle {int(last['Cycle'])}/{cycles} · E = {last['Energy (eV)']:.6f} eV · "
                         f"max |F| = {last['Maximum Force (eV/Å)']:.4f} eV/Å (target {float(progress['fmax']):.3f})")
    log_path = folder / "output.txt"
    if not log_path.exists():
        log_path = folder / "optimization" / "output.txt"
    lines = strip_ansi(read_text(log_path, limit=20_000)).rstrip().splitlines()[-12:] if log_path.exists() else []
    if lines:
        st.code("\n".join(lines), language=None)
    for job in active_jobs:
        st.button("Cancel" if job.get("state") == "queued" else "Stop", key=f"lm_cancel_{job['id']}",
                  icon=":material/close:", on_click=jobs.cancel, args=(job["id"],),
                  help="Take it out of the queue." if job.get("state") == "queued" else
                       "Stop this calculation. What it saved so far stays in the run folder.")


def progress_panel(current):
    """Progress of this project's queued and running calculations; reloads the page when one ends."""
    runs = current.runs()
    active = [r for r in runs if r.get("state") in ACTIVE or
              any(j.get("state") in ACTIVE for j in jobs.jobs_of_run(r["path"]))]
    watched = st.session_state.get("lm_watch") or {}
    seen = set(st.session_state.get("lm_active_seen") or [])
    now_active = {r["path"] for r in active}
    ended = seen - now_active
    finished_jobs = [(job_id, path) for job_id, path in watched.items() if job_state(path, job_id) not in ACTIVE]
    st.session_state.lm_active_seen = sorted(now_active)
    if ended or finished_jobs:
        for job_id, path in finished_jobs:
            watched.pop(job_id, None)
            job = jobs.read_job(path, job_id) or {}
            if job.get("kind") == "optimize" and job.get("state") == "done":
                opt = projects.read_json(Path(path) / "optimization" / "optimization.json") or {}
                if opt.get("final_xyz"):
                    # With the spin state that was asked for: the SCF at the optimized structure ran with it.
                    st.session_state.lm_apply_structure = {
                        "xyz": opt["final_xyz"], "settings": opt.get("settings") or {},
                        "notice": "The geometry optimization finished; the optimized structure is now the molecule. "
                                  "Step through the path with the buttons on the view."}
        st.rerun()
    if not active:
        return
    rows = jobs.overview()
    for run in active[:4]:
        with st.container(border=True):
            _progress_of(run, rows)
    if len(active) > 4:
        st.caption(f"…and {len(active) - 4} more in this project.")


def has_activity(current):
    """Whether anything of this project is queued or running, or a watched job has not been noticed ending."""
    if st.session_state.get("lm_watch") or st.session_state.get("lm_active_seen"):
        return True
    return any(r.get("state") in ACTIVE for r in current.runs())


# ---------------------------------------------------------------- files
def run_files(folder):
    """The files of a run folder that are worth showing, top level first."""
    folder = Path(folder)
    files = []
    for path in folder.rglob("*"):
        relative = path.relative_to(folder)
        if (path.is_file() and relative.parts[0] != "jobs" and not any(part.startswith(".") for part in relative.parts)
                and path.name not in HIDDEN_FILES):
            files.append(path)
    return sorted(files, key=lambda p: (len(p.relative_to(folder).parts), str(p.relative_to(folder)).lower()))


def size_text(size):
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


@st.dialog("File viewer", width="large")
def view_file(path):
    import mol_viewer
    path = Path(path)
    st.markdown(f"**{path.name}** · {size_text(path.stat().st_size)}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".cube":
            text = read_text(path)
            signed = not path.name.startswith("density")
            spin = path.name.startswith("spin_density")
            iso = st.slider("Isovalue", 0.001, 0.2, mol_viewer.SPIN_DENSITY_ISO if spin else 0.05 if signed else 0.02, step=0.001, format="%.3f", key=f"lm_iso_{path}")
            mol_viewer.show(mol_viewer.cube_html(text, iso, signed=signed), height=520)
        else:
            from ase.io import read
            frames = read(str(path), index=":", format="extxyz" if suffix == ".extxyz" else "xyz")
            atoms = frames[-1]
            options = {"toolbar": True}
            if len(frames) > 1:
                labels = []
                for i, frame in enumerate(frames):
                    energy = None
                    with contextlib.suppress(Exception):
                        energy = frame.get_potential_energy()
                    labels.append(f"Frame {i + 1}/{len(frames)}" + (f" · E = {energy:.6f} eV" if energy is not None else ""))
                options["frames"] = [{"positions": f.get_positions(), "label": label} for f, label in zip(frames, labels)]
            mol_viewer.show(mol_viewer.scene_html(atoms, **options), height=520)
            st.caption(f"{atoms.get_chemical_formula()} · {len(atoms)} atoms" + (f" · {len(frames)} frames" if len(frames) > 1 else ""))
    except Exception as exc:
        st.error(f"Could not show {path.name}: {exc}")
    with st.expander("File contents"):
        text = read_text(path, limit=MAX_PREVIEW_CHARS)
        st.code(text[:MAX_PREVIEW_CHARS], language=None)


def file_buttons(path, key, columns=None):
    """View (structures, cube files) in the GUI, or Open (text, CSV) in this computer's program."""
    path = Path(path)
    suffix = path.suffix.lower()
    local = client_is_local()
    slots = columns or st.columns(2)
    if suffix in VIEWABLE:
        if slots[0].button("View", key=f"lm_view_{key}", icon=":material/view_in_ar:", use_container_width=True,
                           help="Show it in the GUI's 3D viewer"):
            view_file(str(path))
    elif suffix in OPENABLE and local:
        program = "VS Code" if projects.load_settings().get("editor") == "vscode" and vscode() and suffix in EDIT_SUFFIXES else (
            "the spreadsheet program" if suffix == ".csv" else "the text editor")
        slots[0].button("Open", key=f"lm_open_{key}", icon=":material/open_in_new:", use_container_width=True,
                        help=f"Open it in {program} of this computer", on_click=_file_action, args=(open_file, str(path)))
    if local and len(slots) > 1:
        slots[1].button("", key=f"lm_reveal_{key}", icon=":material/folder_open:", use_container_width=True,
                        help=f"Show it in {file_manager_name()}", on_click=_file_action, args=(reveal, str(path)))


def file_list(folder, key):
    """Every file of a run folder with its View/Open and Show-in-folder buttons."""
    folder = Path(folder)
    for index, path in enumerate(run_files(folder)):
        row = st.columns([4, 1.3, 0.6], vertical_alignment="center")
        row[0].markdown(f"`{path.relative_to(folder).as_posix()}` <span style='opacity:0.6;font-size:0.8rem'>"
                        f"{size_text(path.stat().st_size)}</span>", unsafe_allow_html=True)
        file_buttons(path, f"{key}_{index}", columns=[row[1], row[2]])


# ---------------------------------------------------------------- loading a saved run into the page
def _set(key, value):
    st.session_state[key] = value
    st.session_state["_keep_" + key] = value


def load_run(run):
    """Make a run's structure and settings the page's (so the run is what the page shows)."""
    record = saved_record(run)
    settings = (record or {}).get("settings") or run.get("settings") or {}
    if not settings:
        return
    dispersion = settings.get("dispersion")
    values = {
        "ds_molecule": "Custom", "ds_xyz_custom": settings["xyz_content"], "ds_xc": settings["xc_functional"],
        "ds_basis": settings["basis_set"], "ds_ao": "SAO" if settings["use_sao_basis"] else "CAO", "ds_aux": settings["auxbasis"],
        "ds_grid": int(settings["grid_level"]), "ds_guess": settings["initial_guess"], "ds_conv": float(settings["conv_crit"]),
        "ds_maxit": int(settings["max_iterations"]), "ds_d3": bool(dispersion), "ds_df": bool(settings.get("density_fitting", True)),
        "ds_level_shift": float(settings.get("level_shift") or 0.0), "ds_damping": float(settings.get("damping") or 0.0),
        **{f"ds_{field}_custom": value for field, value in open_shell.fields(settings).items()},
    }
    if dispersion:
        values.update(ds_d3_damping=dispersion["version"], ds_d3_atm=bool(dispersion["atm"]))
    for key, value in values.items():
        _set(key, value)
    st.session_state.lm_selected = run.get("number")
    if (Path(run["path"]) / "optimization" / "optimization.json").is_file():
        st.session_state.lm_opt_run = run["path"]
    st.session_state.pop("ds_duplicate", None)
    st.session_state.ds_notice = f"Showing run {run.get('number')}: its structure and settings are now the page's."


def runs_table(runs, ha_to_kcal):
    import pandas as pd
    rows = []
    for run in runs:
        s = run.get("settings") or {}
        info = run.get("summary") or {}
        dispersion = s.get("dispersion")
        rows.append({
            "Run": run.get("number"), "Task": "Optimization" if run.get("kind") == "optimize" else "SCF",
            "State": run.get("state"), "Molecule": run.get("formula"), "Charge": s.get("charge", 0),
            # The one the SCF ended with, or the one asked for while there is no result yet.
            "Mult.": info.get("multiplicity", s.get("multiplicity", 1)), "Functional": s.get("xc_functional"),
            "D3": "–" if not dispersion else ("BJ" if dispersion.get("version") == "d3bj" else "zero"),
            "Basis": s.get("basis_set"), "AO": "SAO" if s.get("use_sao_basis") else "CAO",
            "Grid": "–" if s.get("xc_functional") == "HF" else s.get("grid_level"),
            "RI": "on" if s.get("density_fitting", True) else "off",
            "Energy (Ha)": info.get("energy_Ha"), "Gap (eV)": info.get("gap_eV"),
            "Iterations / cycles": info.get("cycles", info.get("iterations")), "Converged": info.get("converged"),
            "Time (s)": None if info.get("wall_time_s") is None else round(float(info["wall_time_s"]) + float(info.get("optimization_s", 0.0)), 2),
            "Device": info.get("device"), "|μ| (D)": info.get("dipole_D"), "max |F| (Ha/Bohr)": info.get("max_force_Ha_per_Bohr"),
            "Analysis": info.get("analysis"),
            "Created": (run.get("created") or "")[:16].replace("T", " "), "Folder": Path(run["path"]).name,
        })
    frame = pd.DataFrame(rows)
    if not frame.empty and frame["Energy (Ha)"].notna().any():
        frame.insert(frame.columns.get_loc("Energy (Ha)") + 1, "ΔE vs lowest (kcal/mol)", (frame["Energy (Ha)"] - frame["Energy (Ha)"].min()) * ha_to_kcal)
    return frame


# ---------------------------------------------------------------- sidebar: queue and preferences
def _set_parallel():
    projects.update_settings(max_parallel=int(st.session_state.lm_parallel))
    with contextlib.suppress(Exception):
        jobs.dispatch()


def _set_editor():
    projects.update_settings(editor="vscode" if st.session_state.lm_editor == "VS Code" else "system")


def _queue_list():
    rows = jobs.overview()
    running = [r for r in rows if r["state"] == "running"]
    waiting = [r for r in rows if r["state"] == "queued"]
    if not rows:
        st.caption("No calculations running.")
        return
    st.caption(f"{len(running)} running · {len(waiting)} waiting")
    for row in rows[:8]:
        line = st.columns([5, 1], vertical_alignment="center")
        mark = ":material/progress_activity:" if row["state"] == "running" else f"#{row.get('position')}"
        line[0].caption(f"{mark} {row.get('label', '')} · {row.get('project', '')}")
        line[1].button("", key=f"lm_q_cancel_{row['job_id']}", icon=":material/close:", on_click=jobs.cancel,
                       args=(row["job_id"],), help="Stop" if row["state"] == "running" else "Take out of the queue")
    if len(rows) > 8:
        st.caption(f"…and {len(rows) - 8} more.")


def sidebar():
    """Calculation queue and local preferences, on every page."""
    settings = projects.load_settings()
    st.sidebar.markdown("**Calculations**")
    st.session_state.lm_parallel = jobs.max_parallel()
    st.sidebar.number_input("At once", min_value=1, max_value=max(1, deployment.max_cores()), key="lm_parallel",
                            on_change=_set_parallel,
                            help="How many calculations run at the same time; the others wait in the queue. Each uses the "
                                 "CPU cores chosen above, so keep (calculations × cores) within this computer's cores.")
    with st.sidebar:
        active = False
        with contextlib.suppress(Exception):
            active = bool(jobs.overview())
        st.fragment(_queue_list, run_every=3 if active else None)()
    if vscode():
        st.session_state.lm_editor = "VS Code" if settings.get("editor") == "vscode" else "System default"
        st.sidebar.radio("Open text files in", ["System default", "VS Code"], key="lm_editor", horizontal=True,
                         on_change=_set_editor)
    close_tab_warning()


def close_tab_warning():
    """Ask before the tab is closed or reloaded (the browser shows its own wording)."""
    import streamlit.components.v1 as components
    with st.sidebar:
        components.html(
            """<script>
            (function () {
              const page = window.parent;
              if (!page || page.__pyfockCloseGuard) return;
              page.__pyfockCloseGuard = true;
              page.addEventListener("beforeunload", function (event) {
                event.preventDefault();
                event.returnValue = "";
                return "";
              });
            })();
            </script>""",
            height=0,
        )
