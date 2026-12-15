"""A queue of calculations for the GUI run on your own computer (local mode).

Each calculation runs as its own Python process (job_runner.py), so:
  * the page stays responsive while it runs, and closing the browser tab does not stop it;
  * no more than the chosen number of calculations run at once; the others wait in the queue;
  * a calculation that crashes (or runs out of memory) cannot take the GUI down with it.

The queue is a folder of small JSON tickets in the app's data folder, shared by every browser tab
and every PyFock GUI on this computer:

    queue/pending/<time>-<job>.json     waiting, oldest first
    queue/running/<job>.json            started, with the process id

A ticket moves from pending/ to running/ by an atomic rename, under a lock, so a job starts once.
When a job ends, its process removes its ticket and starts the next waiting job itself; the GUI
also does this whenever a page is shown, which picks up jobs that were waiting while no GUI ran.

A job's own record lives with its run: <run folder>/jobs/<job>.json (state, times, error) and
<run folder>/jobs/<job>.log (anything the process printed outside the calculation's own log).
Started processes are detached from the GUI, so they finish even if the GUI is stopped.
"""
import contextlib
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import projects

GUI_ROOT = Path(__file__).resolve().parent
RUNNER = GUI_ROOT / "job_runner.py"
MAIN_KINDS = ("scf", "optimize")   # the calculation a run folder is made for; "properties" adds to it
ACTIVE = ("queued", "running")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS")

_CHILDREN = {}  # processes started by this process, so that finished ones are reaped (no zombies)


def inline():
    """PYFOCK_GUI_JOBS=inline runs each job in the calling process, at once (used by the tests)."""
    return os.environ.get("PYFOCK_GUI_JOBS", "").strip().lower() == "inline"


def _queue_dir(*parts):
    path = projects.app_data_dir().joinpath("queue", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _lock():
    return projects.file_lock(_queue_dir() / ".lock")


def max_parallel():
    try:
        return max(1, int(projects.load_settings().get("max_parallel", 1)))
    except (TypeError, ValueError):
        return 1


# ---------------------------------------------------------------- job records
def job_path(run_dir, job_id):
    return Path(run_dir) / "jobs" / f"{job_id}.json"


def read_job(run_dir, job_id):
    return projects.read_json(job_path(run_dir, job_id))


def update_job(run_dir, job_id, **changes):
    """Change a job's record; for the run's main job, also the run's state."""
    path = job_path(run_dir, job_id)
    with projects.file_lock(path.with_suffix(".lock")):
        job = projects.read_json(path) or {}
        job.update(changes)
        projects.write_json(path, job)
    if job.get("kind") in MAIN_KINDS and {"state", "error", "started", "finished"} & set(changes):
        run_changes = {k: changes[k] for k in ("state", "error", "started", "finished") if k in changes}
        projects.update_run(run_dir, **run_changes)
    return job


def jobs_of_run(run_dir):
    folder = Path(run_dir) / "jobs"
    if not folder.is_dir():
        return []
    found = [projects.read_json(p) for p in folder.glob("*.json")]
    return sorted((j for j in found if isinstance(j, dict)), key=lambda j: j.get("submitted", ""))


# ---------------------------------------------------------------- submit, start, cancel
def submit(run_dir, kind, spec, label, project_name=""):
    """Queue a job for a run folder and start it if a slot is free; return the job id."""
    run_dir = Path(run_dir)
    job_id = uuid.uuid4().hex[:12]
    (run_dir / "jobs").mkdir(exist_ok=True)
    stamp = projects.now()
    projects.write_json(job_path(run_dir, job_id), {
        "id": job_id, "kind": kind, "spec": spec, "state": "queued", "submitted": stamp, "label": label,
        "project": project_name, "run_dir": str(run_dir), "pid": None, "started": None, "finished": None, "error": None,
    })
    if inline():
        import job_runner
        job_runner.run_job(run_dir, job_id)
        return job_id
    ticket = {"job_id": job_id, "run_dir": str(run_dir), "label": label, "project": project_name, "submitted": stamp}
    projects.write_json(_queue_dir("pending") / f"{time.time_ns():020d}-{job_id}.json", ticket)
    dispatch()
    return job_id


def dispatch():
    """Clear out jobs whose process ended without saying so, and start waiting jobs while fewer
    than max_parallel() run. A run's jobs run one at a time, in the order they were queued."""
    for pid, child in list(_CHILDREN.items()):  # collect exited processes this one started
        if child.poll() is not None:
            _CHILDREN.pop(pid, None)
    with _lock():
        running = _running_tickets()
        busy = {ticket["run_dir"] for ticket in running}
        limit = max_parallel()
        for path in sorted(_queue_dir("pending").glob("*.json")):
            if len(running) >= limit:
                break
            ticket = projects.read_json(path)
            if not isinstance(ticket, dict) or not Path(ticket.get("run_dir", "")).is_dir():
                path.unlink(missing_ok=True)  # unreadable, or its project was deleted
                continue
            if ticket["run_dir"] in busy:
                continue
            claimed = _queue_dir("running") / f"{ticket['job_id']}.json"
            try:
                os.replace(path, claimed)
            except OSError:
                continue
            try:
                process = _spawn(ticket)
            except Exception as exc:  # could not start Python at all
                claimed.unlink(missing_ok=True)
                update_job(ticket["run_dir"], ticket["job_id"], state="failed", finished=projects.now(),
                           error=f"Could not start the calculation: {exc}")
                continue
            ticket.update(pid=process.pid, started=projects.now(), create_time=_create_time(process.pid))
            projects.write_json(claimed, ticket)
            running.append(ticket)
            busy.add(ticket["run_dir"])


def finished(run_dir, job_id):
    """Called by a job's process when it is done: remove its ticket and start the next job."""
    with _lock():
        (_queue_dir("running") / f"{job_id}.json").unlink(missing_ok=True)
    dispatch()


def cancel(job_id):
    """Take a waiting job out of the queue, or stop a running one."""
    with _lock():
        for path in _queue_dir("pending").glob(f"*-{job_id}.json"):
            ticket = projects.read_json(path) or {}
            path.unlink(missing_ok=True)
            _mark_ended(ticket.get("run_dir"), job_id, "cancelled", "Cancelled before it started.")
        path = _queue_dir("running") / f"{job_id}.json"
        ticket = projects.read_json(path)
        if isinstance(ticket, dict):
            _terminate(ticket.get("pid"), ticket.get("create_time"))
            path.unlink(missing_ok=True)
            _mark_ended(ticket.get("run_dir"), job_id, "cancelled", "Stopped while running.")
    dispatch()


def overview():
    """Running and waiting jobs (dicts: job_id, run_dir, label, project, state, started/submitted, position)."""
    dispatch()
    with _lock():
        running = _running_tickets(reap=False)
        pending = [projects.read_json(p) for p in sorted(_queue_dir("pending").glob("*.json"))]
    rows = [dict(t, state="running") for t in running]
    rows += [dict(t, state="queued", position=i + 1) for i, t in enumerate(p for p in pending if isinstance(p, dict))]
    return rows


# ---------------------------------------------------------------- processes
def _running_tickets(reap=True):
    alive = []
    for path in _queue_dir("running").glob("*.json"):
        ticket = projects.read_json(path)
        if not isinstance(ticket, dict):
            continue
        if _alive(ticket.get("pid"), ticket.get("create_time")):
            alive.append(ticket)
        elif reap:
            path.unlink(missing_ok=True)
            _mark_ended(ticket.get("run_dir"), ticket.get("job_id"), "interrupted",
                        "The calculation's process ended without finishing (it was killed, crashed or ran out of memory).")
    return alive


def _mark_ended(run_dir, job_id, state, error):
    """Record how a job ended unless its own process already did."""
    if not run_dir or not job_id or not job_path(run_dir, job_id).is_file():
        return
    with contextlib.suppress(Exception):
        job = read_job(run_dir, job_id) or {}
        if job.get("state") in ACTIVE:
            update_job(run_dir, job_id, state=state, error=error, finished=projects.now())


def _spawn(ticket):
    run_dir = Path(ticket["run_dir"])
    job = read_job(run_dir, ticket["job_id"]) or {}
    ncores = str(int(((job.get("spec") or {}).get("settings") or {}).get("ncores") or 1))
    # The same data folder as here, as an absolute path: the job runs in the GUI's folder.
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYFOCK_GUI_MODE="local",
               PYFOCK_GUI_DATA_DIR=str(projects.app_data_dir()), **{name: ncores for name in THREAD_VARIABLES})
    env.pop("PYFOCK_GUI_JOBS", None)
    options = {}
    if sys.platform == "win32":
        # Its own process group and a hidden console of its own: closing or pressing Ctrl+C in the
        # GUI's terminal does not stop it, and no window pops up.
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True  # likewise: not stopped by Ctrl+C in the GUI's terminal
    with open(run_dir / "jobs" / f"{ticket['job_id']}.log", "ab") as log:
        process = subprocess.Popen([sys.executable, str(RUNNER), str(run_dir), ticket["job_id"]], cwd=str(GUI_ROOT),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   close_fds=True, **options)
    _CHILDREN[process.pid] = process
    return process


def _create_time(pid):
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def _alive(pid, create_time=None):
    if not pid:
        return False
    child = _CHILDREN.get(pid)
    if child is not None:
        if child.poll() is None:
            return True
        _CHILDREN.pop(pid, None)
        return False
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            process = psutil.Process(pid)
            if create_time and abs(process.create_time() - float(create_time)) > 1.0:
                return False  # the id now belongs to another process
            return process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
        except psutil.AccessDenied:
            return True
    if sys.platform == "win32":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)  # signal 0 only checks; never used on Windows, where it would send Ctrl+C
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate(pid, create_time=None):
    if not _alive(pid, create_time):
        return
    try:
        import psutil
        process = psutil.Process(pid)
        for child in process.children(recursive=True):
            with contextlib.suppress(Exception):
                child.kill()
        process.kill()
        return
    except ImportError:
        pass
    except Exception:
        return
    with contextlib.suppress(OSError):
        os.kill(int(pid), signal.SIGTERM)  # TerminateProcess on Windows
