"""Projects on disk, for the GUI run on your own computer (local mode).

A project is a folder that holds every calculation done in it:

    <projects folder>/Caffeine/
        project.json                    name, format version, the page's last settings and structure
        runs/001_SCF_PBE_def2-SVP/      run.json, structure.xyz, input.py, output.txt, results.json, ...
        runs/002_Opt_PBE-D3_def2-SVP/   ... and optimization/ for a geometry optimization

Every calculation gets a new numbered run folder, so nothing is ever overwritten. Settings that
apply to the whole app (the projects folder, recent projects, how many calculations run at once,
the editor for text files) live in the user's application-data folder, which differs per OS.

Everything here is plain files written atomically (write a temporary file, then rename it), so a
project can be copied, backed up or opened on another computer.
"""
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime
from io import StringIO
from pathlib import Path

import open_shell

SCHEMA = 1                   # format version of project.json and run.json
PROJECT_FILE = "project.json"
RUN_FILE = "run.json"
RUNS_DIR = "runs"
SCRATCH = "Scratch"          # where calculations go before a project is chosen
MAX_NAME_LENGTH = 80
RECENT_COUNT = 8
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
FORBIDDEN_CHARACTERS = '<>:"/\\|?*'

# Settings that change a calculation's result. The core count and the GPU switch do not.
RESULT_SETTINGS = ("basis_set", "auxbasis", "xc_functional", "grid_level", "initial_guess", "conv_crit",
                   "max_iterations", "use_sao_basis", "dispersion")
OPTIMIZER_SETTINGS = ("optimizer", "fmax", "max_cycles")
FINISHED = ("done", "failed", "cancelled", "interrupted")


class ProjectError(Exception):
    """A project could not be created or opened; the message is meant for the user."""


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------- files
def _jsonable(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def write_text(path, text):
    """Write a text file atomically: readers see the old or the new file, never half of one."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:  # Path.write_text has no newline= before 3.10
        handle.write(text)
    for _ in range(50):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows: another process has the file open for a moment
            time.sleep(0.05)
    os.replace(temporary, path)


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2, default=_jsonable, allow_nan=True) + "\n")


def read_json(path, default=None):
    for attempt in range(3):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except (OSError, ValueError):  # replaced while being read (Windows), or not JSON at all
            if attempt == 2:
                return default
            time.sleep(0.05)
    return default


@contextlib.contextmanager
def file_lock(path, timeout=20.0, stale_after=60.0):
    """Hold a lock shared by every process on this computer.

    Making a directory either succeeds or fails atomically on every OS and file system, so the
    lock is a directory. A lock left by a process that died is broken after stale_after seconds
    (locks here are held for milliseconds).
    """
    lock = Path(path)
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > stale_after:
                    os.rmdir(lock)
                    continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"Waited too long for {lock}; delete it if no PyFock GUI is running.")
            time.sleep(0.02)
        except FileNotFoundError:  # the parent folder does not exist yet
            lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.rmdir(lock)


# ---------------------------------------------------------------- app-wide settings
def app_data_dir():
    """The PyFock GUI's own folder in the user's application data (created on first use)."""
    override = os.environ.get("PYFOCK_GUI_DATA_DIR")
    if override:
        path = Path(override).expanduser()
    elif sys.platform == "win32":
        path = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "PyFock GUI"
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / "PyFock GUI"
    else:
        path = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "pyfock-gui"
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


DEFAULT_SETTINGS = {"projects_root": None, "recent": [], "last_project": None, "max_parallel": 1, "editor": "system"}


def load_settings():
    stored = read_json(app_data_dir() / "settings.json", {})
    return {**DEFAULT_SETTINGS, **(stored if isinstance(stored, dict) else {})}


def update_settings(**changes):
    with file_lock(app_data_dir() / ".settings.lock"):
        settings = load_settings()
        settings.update(changes)
        write_json(app_data_dir() / "settings.json", settings)
    return settings


def _documents_folder():
    if sys.platform == "win32":  # Documents may be redirected (for example to OneDrive)
        try:
            import ctypes
            from ctypes import wintypes
            buffer = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer) == 0:  # CSIDL_PERSONAL
                return Path(buffer.value)
        except Exception:
            pass
    documents = Path.home() / "Documents"
    return documents if documents.is_dir() else Path.home()


def projects_root():
    """Where new projects are made: PYFOCK_GUI_PROJECTS_DIR, the folder chosen in the GUI, or
    "PyFock Projects" in the user's Documents."""
    override = os.environ.get("PYFOCK_GUI_PROJECTS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    chosen = load_settings().get("projects_root")
    if chosen:
        return Path(chosen).expanduser().resolve()
    return _documents_folder() / "PyFock Projects"


def remember(project):
    """Note the project as the last one used and put it first among the recent projects."""
    path = str(project.path)
    recent = [path] + [p for p in load_settings().get("recent", []) if p != path]
    update_settings(last_project=path, recent=recent[:RECENT_COUNT])


# ---------------------------------------------------------------- projects
def name_problem(name):
    """Why name cannot be a project (folder) name on any OS, or None when it can."""
    name = (name or "").strip()
    if not name:
        return "Enter a name for the project."
    if len(name) > MAX_NAME_LENGTH:
        return f"Use at most {MAX_NAME_LENGTH} characters."
    bad = sorted({c for c in name if c in FORBIDDEN_CHARACTERS or ord(c) < 32})
    if bad:
        shown = " ".join(c if ord(c) >= 32 else "control characters" for c in bad)
        return f"A project name cannot contain {shown}"
    if name.startswith("."):
        return "A project name cannot start with a dot."
    if name.endswith("."):
        return "A project name cannot end with a dot (Windows does not allow it)."
    if name.split(".")[0].strip().upper() in WINDOWS_RESERVED:
        return f"“{name}” is a reserved name on Windows; choose another."
    return None


def is_project(path):
    return (Path(path) / PROJECT_FILE).is_file()


def _empty_leftover(path):
    """A folder left by a project or run that failed while being created: nothing in it but empty folders."""
    path = Path(path)
    return path.is_dir() and not any(p.is_file() for p in path.rglob("*"))


def create_project(root, name):
    problem = name_problem(name)
    if problem:
        raise ProjectError(problem)
    name = name.strip()
    root = Path(root).expanduser()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ProjectError(f"Could not create the projects folder {root}: {exc.strerror or exc}") from None
    # macOS and Windows file systems ignore case: "Water" and "water" would be the same folder.
    clash = next((p for p in root.iterdir() if p.name.casefold() == name.casefold()), None)
    if clash is not None and not (clash.name == name and _empty_leftover(clash)):
        raise ProjectError(f"“{clash.name}” already exists in {root}. Open it, or choose another name.")
    path = root / name
    made = clash is None
    try:
        path.mkdir(exist_ok=not made)
        (path / RUNS_DIR).mkdir(exist_ok=True)
        stamp = now()
        write_json(path / PROJECT_FILE, {"schema": SCHEMA, "app": "PyFock GUI", "name": name, "created": stamp,
                                         "modified": stamp, "state": {}})
    except Exception as exc:
        if _empty_leftover(path):  # leave nothing half made behind
            shutil.rmtree(path, ignore_errors=True)
        if isinstance(exc, OSError):
            raise ProjectError(f"Could not create {path}: {exc.strerror or exc}") from None
        raise
    return Project(path)


def open_or_create(root, name):
    path = Path(root).expanduser() / name
    return Project(path) if is_project(path) else create_project(root, name)


def list_projects(root):
    """Projects directly inside root, most recently changed first: dicts with name, path, modified, runs."""
    root = Path(root).expanduser()
    found = []
    if not root.is_dir():
        return found
    for folder in root.iterdir():
        meta = read_json(folder / PROJECT_FILE) if folder.is_dir() else None
        if isinstance(meta, dict) and "schema" in meta:
            runs = folder / RUNS_DIR
            count = sum(1 for p in runs.iterdir() if (p / RUN_FILE).is_file()) if runs.is_dir() else 0
            found.append({"name": meta.get("name", folder.name), "path": str(folder), "modified": meta.get("modified", ""),
                          "runs": count})
    return sorted(found, key=lambda p: p["modified"], reverse=True)


class Project:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        meta = read_json(self.path / PROJECT_FILE)
        if not isinstance(meta, dict) or "schema" not in meta:
            raise ProjectError(f"{self.path} is not a PyFock GUI project: it has no readable {PROJECT_FILE}.")
        if int(meta["schema"]) > SCHEMA:
            raise ProjectError(f"“{meta.get('name', self.path.name)}” was saved by a newer PyFock GUI. Update the GUI to open it.")
        self.meta = meta
        self.runs_dir.mkdir(exist_ok=True)

    def __eq__(self, other):
        return isinstance(other, Project) and other.path == self.path

    @property
    def name(self):
        return self.meta.get("name", self.path.name)

    @property
    def runs_dir(self):
        return self.path / RUNS_DIR

    def _lock(self):
        return file_lock(self.path / ".lock")

    def state(self):
        """The page's settings and structure as last saved in this project."""
        return dict(self.meta.get("state") or {})

    def save_state(self, state):
        with self._lock():
            meta = read_json(self.path / PROJECT_FILE) or self.meta
            meta["state"] = state
            meta["modified"] = now()
            write_json(self.path / PROJECT_FILE, meta)
            self.meta = meta

    def runs(self):
        """Every run's record (run.json, plus its folder as "path"), in order of run number."""
        records = []
        for folder in self.runs_dir.iterdir():
            record = read_json(folder / RUN_FILE) if folder.is_dir() else None
            if isinstance(record, dict):
                record["path"] = str(folder)
                records.append(record)
        return sorted(records, key=lambda r: r.get("number", 0))

    def new_run(self, kind, settings, optimizer=None, extra=None):
        """Make the next numbered run folder and its run.json (state "queued"); return the record."""
        settings = {k: v for k, v in settings.items() if k != "use_gpu"}
        method = f"{settings['xc_functional']}{'-D3' if settings.get('dispersion') else ''}"
        state = open_shell.describe(settings)
        slug = re.sub(r"[^A-Za-z0-9_.+-]+", "-", f"{'Opt' if kind == 'optimize' else 'SCF'}_{method}_{settings['basis_set']}")
        with self._lock():
            for leftover in self.runs_dir.iterdir():  # a run that failed while being created (under this lock, no other is)
                if leftover.is_dir() and _empty_leftover(leftover):
                    shutil.rmtree(leftover, ignore_errors=True)
            numbers = [int(m.group(1)) for p in self.runs_dir.iterdir() if (m := re.match(r"(\d+)_", p.name))]
            number = max(numbers, default=0) + 1
            folder = self.runs_dir / f"{number:03d}_{slug}"
            folder.mkdir()
            record = {
                "schema": SCHEMA, "number": number, "id": uuid.uuid4().hex[:12], "kind": kind,
                "title": f"{'Optimization' if kind == 'optimize' else 'SCF'} · {method}/{settings['basis_set']}{f' · {state}' if state else ''}",
                "formula": formula(settings["xyz_content"]), "created": now(), "state": "queued",
                "settings": settings, "optimizer": optimizer,
                "fingerprint": fingerprint(settings, optimizer),
                # The structure the SCF runs on; for an optimization, known once it has finished.
                "scf_fingerprint": None if kind == "optimize" else fingerprint(settings),
                "summary": {}, "error": None, "started": None, "finished": None, **(extra or {}),
            }
            try:
                write_json(folder / RUN_FILE, record)
            except Exception:
                with contextlib.suppress(OSError):
                    folder.rmdir()  # no empty run folder left behind
                raise
        record["path"] = str(folder)
        with contextlib.suppress(OSError):
            self.save_state(self.state())  # marks the project as changed
        return record


def read_run(run_dir):
    record = read_json(Path(run_dir) / RUN_FILE)
    if isinstance(record, dict):
        record["path"] = str(run_dir)
    return record


def update_run(run_dir, **changes):
    """Change fields of a run's run.json (several processes may do this, so under the run's lock)."""
    run_dir = Path(run_dir)
    with file_lock(run_dir / ".lock"):
        record = read_json(run_dir / RUN_FILE) or {}
        for key, value in changes.items():
            if key == "summary":
                record["summary"] = {**record.get("summary", {}), **value}
            else:
                record[key] = value
        write_json(run_dir / RUN_FILE, record)
    record["path"] = str(run_dir)
    return record


# ---------------------------------------------------------------- what makes two calculations the same
def _atoms(xyz_text):
    from ase.io import read
    return read(StringIO(xyz_text.strip() + "\n"), format="xyz")


def formula(xyz_text):
    try:
        return _atoms(xyz_text).get_chemical_formula()
    except Exception:
        return "?"


def structure_key(xyz_text):
    """The structure as elements and coordinates rounded to 10⁻⁵ Å, so that the title line,
    spacing and number formatting of the XYZ text do not matter."""
    try:
        atoms = _atoms(xyz_text)
    except Exception:
        return " ".join(xyz_text.split())
    rows = [f"{symbol} " + " ".join(f"{round(float(x), 5) + 0.0:.5f}" for x in position)
            for symbol, position in zip(atoms.get_chemical_symbols(), atoms.get_positions())]
    return ";".join(rows)


def fingerprint(settings, optimizer=None):
    """Identifies a calculation: same fingerprint, same result. Leaves out the core count and the GPU."""
    chosen = {key: settings.get(key) for key in RESULT_SETTINGS}
    chosen["auxbasis"] = (chosen["auxbasis"] or "").strip()
    chosen["conv_crit"] = float(chosen["conv_crit"])
    chosen["max_iterations"] = int(chosen["max_iterations"])
    if chosen["xc_functional"] == "HF":
        chosen["grid_level"] = None  # HF has no grid
    if not settings.get("density_fitting", True):  # added only then, so runs saved before the choice still match
        chosen.update(density_fitting=False, auxbasis="")
    chosen.update(open_shell.fingerprint(settings))  # nothing for a neutral closed shell, so these also still match
    data = {"structure": structure_key(settings["xyz_content"]), "settings": chosen}
    if optimizer:
        data["optimizer"] = {"optimizer": optimizer["optimizer"], "fmax": float(optimizer["fmax"]),
                             "max_cycles": int(optimizer["max_cycles"])}
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]
