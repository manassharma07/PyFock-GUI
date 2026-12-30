"""Local mode: projects on disk, the calculation queue, the job runner, and the Home page with them.

PyFock is replaced by the fakes of test_home.py. The queue tests start real processes (a stand-in
for job_runner.py that only sleeps), so they check the queue itself: order, the limit on how many
run at once, cancelling, and noticing processes that died.
"""
import contextlib
import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

import jobs
import job_runner
import projects
from dft_options import EXAMPLE_MOLECULES
from test_home import fake_optimization, fake_scf

PAGE = str(Path(__file__).resolve().parents[1] / "Home.py")  # AppTest resolves relative paths against tests/
SETTINGS = dict(xyz_content=EXAMPLE_MOLECULES["Water"], basis_set="sto-3g", auxbasis="def2-universal-jfit", xc_functional="PBE",
                grid_level=3, initial_guess="sano", conv_crit=1e-6, max_iterations=20, ncores=1, use_sao_basis=True, dispersion=None)


@contextlib.contextmanager
def local_session(folder, inline=True):
    """Local mode with its projects and app data in folder; jobs run at once in this process when inline."""
    variables = {"PYFOCK_GUI_MODE": "local", "PYFOCK_GUI_DATA_DIR": str(Path(folder) / "appdata"),
                 "PYFOCK_GUI_PROJECTS_DIR": str(Path(folder) / "projects"), "PYFOCK_GUI_JOBS": "inline" if inline else ""}
    with patch.dict(os.environ, variables):
        yield Path(folder)


def scf_with_restart(settings, start_dmat=None):
    return fake_scf(settings)


def wait_for(condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return False


class ProjectsTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.session = local_session(self.folder.name)
        self.session.__enter__()
        self.root = projects.projects_root()

    def tearDown(self):
        self.session.__exit__(None, None, None)
        self.folder.cleanup()

    def test_names_that_work_on_every_os(self):
        for good in ("Caffeine", "Water dimer – PBE0", "H2O.2026", "Ügyes molekula"):
            self.assertIsNone(projects.name_problem(good), good)
        for bad, why in (("", "Enter a name"), ("a/b", "cannot contain"), ('x:"y"', "cannot contain"), ("CON", "reserved"),
                         ("lpt1.txt", "reserved"), ("trailing.", "end with a dot"), (".hidden", "start with a dot"),
                         ("x" * 81, "at most")):
            self.assertIn(why, projects.name_problem(bad), bad)

    def test_create_open_and_list(self):
        made = projects.create_project(self.root, "Caffeine")
        self.assertTrue((made.path / "project.json").is_file() and (made.path / "runs").is_dir())
        with self.assertRaisesRegex(projects.ProjectError, "already exists"):
            projects.create_project(self.root, "caffeine")  # same folder on macOS and Windows
        made.save_state({"ds_xc": "PBE0"})
        self.assertEqual(projects.Project(made.path).state(), {"ds_xc": "PBE0"})
        self.assertEqual([p["name"] for p in projects.list_projects(self.root)], ["Caffeine"])
        with self.assertRaisesRegex(projects.ProjectError, "not a PyFock GUI project"):
            projects.Project(self.root)
        data = json.loads((made.path / "project.json").read_text())
        data["schema"] = projects.SCHEMA + 1
        (made.path / "project.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(projects.ProjectError, "newer PyFock GUI"):
            projects.Project(made.path)

    def test_a_half_made_project_or_run_is_cleaned_up_and_its_name_free(self):
        # What a project or run left when writing its JSON failed: folders without files
        (self.root / "Water" / "runs").mkdir(parents=True)
        made = projects.create_project(self.root, "Water")
        self.assertTrue(made.path.joinpath("project.json").is_file())
        (made.runs_dir / "001_SCF_LDA_sto-3g").mkdir()
        self.assertEqual(made.new_run("scf", SETTINGS)["number"], 1)
        self.assertEqual([p.name for p in made.runs_dir.iterdir()], ["001_SCF_PBE_sto-3g"])
        # A folder with files in it is never taken over
        (self.root / "Data").mkdir()
        (self.root / "Data" / "notes.txt").write_text("mine")
        with self.assertRaisesRegex(projects.ProjectError, "already exists"):
            projects.create_project(self.root, "Data")
        # Nothing is left behind when writing fails
        with patch("projects.write_json", side_effect=OSError(28, "No space left on device")):
            with self.assertRaisesRegex(projects.ProjectError, "No space left"):
                projects.create_project(self.root, "Full disk")
            with self.assertRaises(OSError):
                made.new_run("scf", SETTINGS)
        self.assertFalse((self.root / "Full disk").exists())
        self.assertEqual(len(list(made.runs_dir.iterdir())), 1)

    def test_runs_are_numbered_and_never_reused(self):
        made = projects.create_project(self.root, "Numbers")
        first = made.new_run("scf", SETTINGS)
        second = made.new_run("optimize", SETTINGS, optimizer={"optimizer": "LBFGS", "fmax": 0.02, "max_cycles": 50})
        self.assertEqual((first["number"], second["number"]), (1, 2))
        self.assertTrue(Path(first["path"]).name.startswith("001_SCF_PBE_sto-3g"))
        self.assertTrue(Path(second["path"]).name.startswith("002_Opt_PBE_sto-3g"))
        self.assertIsNone(second["scf_fingerprint"])  # known once the optimization has finished
        import shutil
        shutil.rmtree(second["path"])
        self.assertEqual(made.new_run("scf", SETTINGS)["number"], 2)
        self.assertEqual([r["number"] for r in made.runs()], [1, 2])

    def test_fingerprint_is_the_calculation_not_its_formatting(self):
        same = dict(SETTINGS, ncores=8, use_gpu=True,
                    xyz_content="3\nanother title\nO  0.0 0.0 0.11779\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n")
        self.assertEqual(projects.fingerprint(SETTINGS), projects.fingerprint(same))
        self.assertNotEqual(projects.fingerprint(SETTINGS), projects.fingerprint(dict(SETTINGS, basis_set="6-31G")))
        moved = SETTINGS["xyz_content"].replace("0.117790", "0.117800")
        self.assertNotEqual(projects.fingerprint(SETTINGS), projects.fingerprint(dict(SETTINGS, xyz_content=moved)))
        hf = dict(SETTINGS, xc_functional="HF")
        self.assertEqual(projects.fingerprint(hf), projects.fingerprint(dict(hf, grid_level=5)))  # HF has no grid
        optimizer = {"optimizer": "LBFGS", "fmax": 0.02, "max_cycles": 50}
        self.assertNotEqual(projects.fingerprint(SETTINGS), projects.fingerprint(SETTINGS, optimizer))
        self.assertNotEqual(projects.fingerprint(SETTINGS, optimizer), projects.fingerprint(SETTINGS, dict(optimizer, fmax=0.01)))

    def test_settings_and_recent_projects(self):
        made = projects.create_project(self.root, "Recent")
        projects.remember(made)
        settings = projects.load_settings()
        self.assertEqual(settings["last_project"], str(made.path))
        self.assertEqual(settings["recent"], [str(made.path)])
        projects.update_settings(max_parallel=3)
        self.assertEqual(jobs.max_parallel(), 3)


class RunnerTest(unittest.TestCase):
    """job_runner.py, run in this process (inline), with PyFock replaced by fakes."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.session = local_session(self.folder.name)
        self.session.__enter__()
        self.project = projects.create_project(projects.projects_root(), "Runner")

    def tearDown(self):
        self.session.__exit__(None, None, None)
        self.folder.cleanup()

    def submit(self, kind, tasks=(), settings=SETTINGS, optimizer=None):
        run = self.project.new_run(kind, settings, optimizer=optimizer)
        spec = {"settings": settings, "tasks": list(tasks), "use_gpu": False}
        if optimizer:
            spec["optimizer"] = optimizer
        job = jobs.submit(run["path"], kind, spec, "test", self.project.name)
        return Path(run["path"]), job

    def test_scf_with_properties_saves_every_file(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf), \
             patch("calculation_workflow.calculate_dipole", return_value=np.array([0.0, 0.0, 0.7])), \
             patch("calculation_workflow.generate_cube", return_value="cube text"):
            folder, job = self.submit("scf", [{"kind": "dipole"}, {"kind": "homo_lumo", "resolution": 30}])
        self.assertEqual(jobs.read_job(folder, job)["state"], "done")
        run = projects.read_run(folder)
        self.assertEqual(run["state"], "done")
        self.assertAlmostEqual(run["summary"]["energy_Ha"], -76.35)
        self.assertGreater(run["summary"]["dipole_D"], 1.7)
        record = json.loads((folder / "results.json").read_text())
        self.assertEqual([c["file"] for c in record["cubes"]], ["cubes/MO_4_30.cube", "cubes/MO_5_30.cube"])
        for name in ("structure.xyz", "input.py", "output.txt", "density_matrix.npy", "density_matrix.csv", "orbital_energies.csv",
                     "cubes/MO_4_30.cube"):
            self.assertTrue((folder / name).is_file(), name)
        script = (folder / "input.py").read_text()
        compile(script, "input.py", "exec")
        self.assertIn("get_dipole_moment", script)

    def test_properties_later_and_forces_restart_from_the_saved_density(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf):
            folder, _ = self.submit("scf")
        with patch("calculation_workflow.run_scf", side_effect=scf_with_restart) as restart, \
             patch("calculation_workflow.build_system", return_value=(None, None)), \
             patch("calculation_workflow.calculate_forces", return_value=np.full((3, 3), 0.01)), \
             patch("calculation_workflow.calculate_dipole", side_effect=RuntimeError("no integrals today")):
            job = jobs.submit(folder, "properties", {"tasks": [{"kind": "forces"}, {"kind": "dipole"}], "ncores": 2}, "test")
        self.assertEqual(jobs.read_job(folder, job)["state"], "done")
        self.assertEqual(restart.call_count, 1)
        np.testing.assert_allclose(restart.call_args.kwargs["start_dmat"], np.eye(7))
        self.assertEqual(restart.call_args[0][0]["ncores"], 2)
        record = json.loads((folder / "results.json").read_text())
        self.assertIsNotNone(record["forces_Ha_per_Bohr"])
        self.assertTrue((folder / "forces.csv").is_file())
        self.assertEqual([e["task"] for e in record["errors"]], ["dipole"])  # one failure does not stop the rest
        self.assertIn("no integrals today", record["errors"][0]["message"])
        self.assertEqual(projects.read_run(folder)["state"], "done")  # the run itself is still fine

    def test_failed_scf_is_recorded_with_its_output(self):
        def broken(settings):
            print("partial output")
            raise ValueError("SCF exploded")
        with patch("calculation_workflow.run_scf", side_effect=broken):
            folder, job = self.submit("scf")
        self.assertEqual(jobs.read_job(folder, job)["state"], "failed")
        run = projects.read_run(folder)
        self.assertEqual((run["state"], run["error"]), ("failed", "SCF exploded"))
        log = (folder / "output.txt").read_text()
        self.assertIn("partial output", log)
        self.assertIn("Traceback", log)

    def test_optimization_then_scf_at_the_optimized_structure(self):
        optimizer = {"optimizer": "LBFGS", "fmax": 0.02, "max_cycles": 50}
        with patch("geometry_optimization.run_optimization", side_effect=fake_optimization), \
             patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf:
            folder, job = self.submit("optimize", optimizer=optimizer)
        self.assertEqual(jobs.read_job(folder, job)["state"], "done")
        opt = json.loads((folder / "optimization" / "optimization.json").read_text())
        self.assertTrue(opt["converged"])
        self.assertEqual(scf.call_args[0][0]["xyz_content"], opt["final_xyz"])
        run = projects.read_run(folder)
        self.assertEqual(run["scf_fingerprint"], projects.fingerprint(dict(SETTINGS, xyz_content=opt["final_xyz"])))
        self.assertEqual(run["summary"]["cycles"], 2)
        for name in ("trajectory.extxyz", "optimized_structure.xyz", "optimize.py", "progress.json", "start_structure.xyz"):
            self.assertTrue((folder / "optimization" / name).is_file(), name)
        compile((folder / "optimization" / "optimize.py").read_text(), "optimize.py", "exec")
        # The forces of its last step are the run's forces.
        record = json.loads((folder / "results.json").read_text())
        self.assertEqual(record["forces_source"], "optimization")
        self.assertEqual(record["actions"], [{"kind": "forces"}])
        largest = np.linalg.norm(record["forces_Ha_per_Bohr"], axis=1).max()
        self.assertAlmostEqual(largest * 51.4221, opt["records"][-1]["Maximum Force (eV/Å)"], places=5)
        self.assertAlmostEqual(run["summary"]["max_force_Ha_per_Bohr"], largest)
        self.assertEqual(len((folder / "forces.csv").read_text().splitlines()), 4)


FAKE_RUNNER = textwrap.dedent('''
    import os, sys, time
    sys.path.insert(0, os.getcwd())
    import jobs, projects
    jobs.RUNNER = os.path.abspath(__file__)  # the next job it starts is a stand-in too
    run_dir, job_id = sys.argv[1], sys.argv[2]
    job = jobs.read_job(run_dir, job_id)
    if job["spec"].get("vanish"):
        os._exit(1)  # dies without a word, like a crash or running out of memory
    jobs.update_job(run_dir, job_id, state="running", started=projects.now(), pid=os.getpid())
    time.sleep(job["spec"].get("seconds", 0.5))
    jobs.update_job(run_dir, job_id, state="done", finished=projects.now())
    jobs.finished(run_dir, job_id)
''')


class QueueTest(unittest.TestCase):
    """Real processes: a stand-in runner that sleeps, so this checks the queue and not PyFock."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.session = local_session(self.folder.name, inline=False)
        self.session.__enter__()
        runner = Path(self.folder.name) / "fake_runner.py"
        runner.write_text(FAKE_RUNNER)
        self.runner = patch("jobs.RUNNER", runner)
        self.runner.start()
        self.project = projects.create_project(projects.projects_root(), "Queue")

    def tearDown(self):
        for row in jobs.overview():
            jobs.cancel(row["job_id"])
        self.runner.stop()
        self.session.__exit__(None, None, None)
        self.folder.cleanup()

    def submit(self, **spec):
        run = self.project.new_run("scf", SETTINGS)
        return Path(run["path"]), jobs.submit(run["path"], "scf", dict({"settings": SETTINGS}, **spec), "test", "Queue")

    def state(self, item):
        return (jobs.read_job(*item) or {}).get("state")

    def test_one_at_a_time_in_order_and_each_job_starts_the_next(self):
        items = [self.submit(seconds=0.6) for _ in range(3)]
        rows = jobs.overview()
        self.assertEqual([r["state"] for r in rows], ["running", "queued", "queued"])
        # No more dispatch() from here: each finishing job starts the next one itself.
        self.assertTrue(wait_for(lambda: all(self.state(i) == "done" for i in items)), [self.state(i) for i in items])
        starts = [jobs.read_job(*i)["started"] for i in items]
        ends = [jobs.read_job(*i)["finished"] for i in items]
        self.assertTrue(ends[0] <= starts[1] and ends[1] <= starts[2], (starts, ends))
        self.assertEqual(jobs.overview(), [])

    def test_two_at_once(self):
        projects.update_settings(max_parallel=2)
        items = [self.submit(seconds=1.0) for _ in range(3)]
        self.assertEqual([r["state"] for r in jobs.overview()], ["running", "running", "queued"])
        self.assertTrue(wait_for(lambda: all(self.state(i) == "done" for i in items)))

    def test_cancel_waiting_and_running_jobs(self):
        first, second = self.submit(seconds=20), self.submit(seconds=0.2)
        jobs.cancel(second[1])
        self.assertEqual(self.state(second), "cancelled")
        self.assertEqual(projects.read_run(second[0])["state"], "cancelled")
        self.assertTrue(wait_for(lambda: self.state(first) == "running"))
        jobs.cancel(first[1])
        self.assertEqual(self.state(first), "cancelled")
        self.assertEqual(jobs.overview(), [])

    def test_a_process_that_dies_is_noticed(self):
        item = self.submit(vanish=True)
        self.assertTrue(wait_for(lambda: (jobs.dispatch() or True) and self.state(item) == "interrupted"))
        self.assertIn("ended without finishing", projects.read_run(item[0])["error"])

    def test_jobs_of_one_run_wait_for_each_other(self):
        projects.update_settings(max_parallel=4)
        folder, first = self.submit(seconds=0.8)
        second = jobs.submit(folder, "properties", {"tasks": [], "seconds": 0.1}, "more", "Queue")
        self.assertEqual([r["state"] for r in jobs.overview()], ["running", "queued"])
        self.assertTrue(wait_for(lambda: self.state((folder, second)) == "done"))
        self.assertGreaterEqual(jobs.read_job(folder, second)["started"], jobs.read_job(folder, first)["finished"])


class OpenFilesTest(unittest.TestCase):
    """Which program each OS is asked to start (nothing is started): text files go to an editor and
    are never run, tables to the spreadsheet program, and only files inside the projects folder."""

    def setUp(self):
        import local_mode
        self.local_mode = local_mode
        self.folder = tempfile.TemporaryDirectory()
        self.session = local_session(self.folder.name)
        self.session.__enter__()
        run = Path(self.folder.name, "projects", "P", "runs", "001")
        run.mkdir(parents=True)
        self.script, self.table = run / "input.py", run / "forces.csv"
        self.script.write_text("print(1)\n")
        self.table.write_text("a,b\n")
        self.launched = patch.object(local_mode, "_launch")
        self.launch = self.launched.start()

    def tearDown(self):
        self.launched.stop()
        self.session.__exit__(None, None, None)
        self.folder.cleanup()

    def on(self, platform):
        from types import SimpleNamespace
        return patch.object(self.local_mode, "sys", SimpleNamespace(platform=platform))

    def test_macos(self):
        with self.on("darwin"), patch.object(self.local_mode.subprocess, "run") as run:
            self.local_mode.open_file(self.script)
            self.launch.assert_called_with(["open", "-t", str(self.script.resolve())])  # TextEdit, not Python Launcher
            run.return_value.returncode = 0
            self.local_mode.open_file(self.table)
            run.assert_called_with(["open", str(self.table.resolve())], capture_output=True)
            run.return_value.returncode = 1  # no program for the type: read it as text
            self.local_mode.open_file(self.table)
            self.launch.assert_called_with(["open", "-t", str(self.table.resolve())])
            self.local_mode.reveal(self.table)
            self.launch.assert_called_with(["open", "-R", str(self.table.resolve())])

    def test_windows(self):
        with self.on("win32"), patch.object(self.local_mode.os, "startfile", create=True) as startfile:
            self.local_mode.open_file(self.script)
            startfile.assert_called_with(str(self.script.resolve()), "edit")  # "open" would run the script
            startfile.side_effect = [OSError("no edit verb"), None]
            self.local_mode.open_file(self.script)
            self.launch.assert_called_with(["notepad.exe", str(self.script.resolve())])
            startfile.side_effect = None
            self.local_mode.open_file(self.table)
            startfile.assert_called_with(str(self.table.resolve()))
            self.local_mode.reveal(self.table)
            self.launch.assert_called_with(["explorer", f"/select,{self.table.resolve()}"])

    def test_linux_and_vscode(self):
        with self.on("linux"), patch.object(self.local_mode.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"):
            self.local_mode.open_file(self.script)
            self.launch.assert_called_with(["/usr/bin/xdg-open", str(self.script.resolve())])
            self.local_mode.reveal(self.script)
            self.launch.assert_called_with(["/usr/bin/xdg-open", str(self.script.parent.resolve())])
            projects.update_settings(editor="vscode")
            self.local_mode.open_file(self.script)
            self.launch.assert_called_with(["/usr/bin/code", str(self.script.resolve())])
            self.local_mode.open_file(self.table)  # tables still go to the spreadsheet program
            self.launch.assert_called_with(["/usr/bin/xdg-open", str(self.table.resolve())])

    def test_only_inside_the_projects_folder_and_from_this_computer(self):
        outside = Path(self.folder.name) / "elsewhere.txt"
        outside.write_text("x")
        with self.assertRaises(PermissionError):
            self.local_mode.open_file(outside)
        with patch.object(self.local_mode, "client_is_local", return_value=False), self.assertRaises(PermissionError):
            self.local_mode.open_file(self.script)
        self.launch.assert_not_called()


class HomeProjectsTest(unittest.TestCase):
    """The Home page on your own computer, with jobs run inline and PyFock replaced by fakes."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.session = local_session(self.folder.name)
        self.session.__enter__()

    def tearDown(self):
        self.session.__exit__(None, None, None)
        self.folder.cleanup()

    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def runs(self, name="Scratch"):
        return projects.Project(Path(self.folder.name) / "projects" / name).runs()

    def has_results(self, app):
        return any(m.label == "Total energy" for m in app.metric)

    def method(self, app):
        return tuple(app.session_state[key] for key in ("ds_xc", "ds_basis", "ds_aux"))

    def test_the_default_method_and_projects_from_before_it(self):
        """New projects start with B3LYP/def2-TZVP; one whose runs used the former defaults still opens with its results."""
        new, former = ("B3LYP", "def2-TZVP", "def2-universal-jkfit"), ("LDA", "sto-3g", "def2-universal-jfit")
        meta = Path(self.folder.name) / "projects" / "Scratch" / "project.json"
        with patch("calculation_workflow.run_scf", side_effect=fake_scf):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(self.method(app), new)
            self.button(app, "Run SCF").click().run()
            settings = self.runs()[0]["settings"]
            self.assertEqual((settings["xc_functional"], settings["basis_set"], settings["auxbasis"]), new)
            app = AppTest.from_file(PAGE).run(timeout=60)  # the GUI started again
            self.assertEqual(self.method(app), new)
            self.assertTrue(self.has_results(app))

            # As an earlier version left it: a run with the defaults of then, and a state that does not name them.
            for key, value in zip(("ds_xc", "ds_basis"), former):
                next(w for w in app.selectbox if w.key == key).set_value(value).run()
            self.assertEqual(self.method(app), former)
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            saved = json.loads(meta.read_text())
            for key in ("ds_xc", "ds_basis", "ds_aux"):
                del saved["state"][key]
            meta.write_text(json.dumps(saved))
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertEqual(self.method(app), former)
            self.assertTrue(self.has_results(app))

    def test_runs_are_saved_shown_again_and_never_overwritten(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("calculation_workflow.calculate_dipole", return_value=np.array([0.0, 0.0, 0.7])) as dipole:
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(app.exception)
            self.assertTrue((Path(self.folder.name) / "projects" / "Scratch" / "project.json").is_file())
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual([r["state"] for r in self.runs()], ["done"])
            self.assertTrue(self.has_results(app))
            self.assertFalse(any(b.label == "Download everything (ZIP)" for b in app.get("download_button")))
            self.assertTrue(any(b.label == "Open" for b in app.button))   # input.py, output.txt, ... in the editor
            self.assertTrue(any(b.label == "View" for b in app.button))   # structure.xyz in the 3D viewer

            # The same calculation again: a reminder, and nothing runs until the user decides
            self.button(app, "Run SCF").click().run()
            self.assertTrue(any("already done as **Run 1**" in w.value for w in app.warning))
            self.assertEqual(scf.call_count, 1)
            self.button(app, "Run again").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(scf.call_count, 2)
            self.assertEqual([r["number"] for r in self.runs()], [1, 2])
            self.assertTrue(all((Path(r["path"]) / "results.json").is_file() for r in self.runs()))

            # Other settings: no results; the earlier settings again: the saved results, without a new SCF
            next(w for w in app.selectbox if w.label == "Basis set").set_value("6-31G").run()
            self.assertFalse(self.has_results(app))
            self.assertTrue(any("No run in **Scratch**" in c.value for c in app.caption))
            next(w for w in app.selectbox if w.label == "Basis set").set_value("def2-TZVP").run()
            self.assertTrue(self.has_results(app))
            self.assertEqual(scf.call_count, 2)

            # A property later is added to the run shown (run 2), from its saved files
            with patch("calculation_workflow.build_system", return_value=(None, None)):
                self.button(app, "Compute dipole moment").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(dipole.call_count, 1)
            self.assertTrue(any(m.label == "Total dipole" for m in app.metric))
            self.assertIsNotNone(json.loads((Path(self.runs()[1]["path"]) / "results.json").read_text())["dipole_au"])
            self.assertEqual(scf.call_count, 2)

            # Asking for it with the SCF again offers to add only what is missing
            self.button(app, "Run SCF").click().run()
            self.assertFalse(any(b.label.startswith("Add") for b in app.button))  # nothing missing

        # Reopening the GUI (a new browser session) opens the project with its structure, settings and results
        app = AppTest.from_file(PAGE).run(timeout=60)
        self.assertFalse(app.exception)
        self.assertTrue(self.has_results(app))
        history = next(d for d in app.dataframe if "Run" in d.value.columns)
        self.assertEqual(list(history.value["Run"]), [1, 2])

    def test_new_project_and_opening_the_old_one_again(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf):
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(w for w in app.selectbox if w.label == "Functional").set_value("PBE").run()
            self.button(app, "Run SCF").click().run()
            next(t for t in app.text_input if t.label == "Project name").set_value("Water study").run()
            self.button(app, "Create project").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Created “Water study”" in s.value for s in app.success))
            self.assertEqual(self.runs("Water study"), [])
            self.assertFalse(self.has_results(app))
            self.assertEqual(next(w for w in app.selectbox if w.label == "Functional").value, "PBE")  # starts from the page
            next(w for w in app.selectbox if w.label == "Functional").set_value("BLYP").run()

            next(w for w in app.selectbox if w.label == "Project").set_value(str(Path(self.folder.name, "projects", "Scratch").resolve())).run()
            self.button(app, "Open").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(next(w for w in app.selectbox if w.label == "Functional").value, "PBE")
            self.assertTrue(self.has_results(app))
            self.assertEqual(projects.Project(Path(self.folder.name, "projects", "Water study")).state()["ds_xc"], "BLYP")

            next(t for t in app.text_input if t.label == "Project name").set_value("scratch").run()
            self.button(app, "Create project").click().run()
            self.assertTrue(any("already exists" in e.value for e in app.error))

    def test_optimization_makes_the_optimized_structure_the_molecule(self):
        with patch("geometry_optimization.run_optimization", side_effect=fake_optimization), \
             patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf:
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(r for r in app.radio if r.label == "Task").set_value("Optimize geometry").run()
            self.button(app, "Optimize geometry").click().run()
            self.assertFalse(app.exception, app.exception)
            run = self.runs()[0]
            self.assertEqual((run["kind"], run["state"]), ("optimize", "done"))
            opt = json.loads((Path(run["path"]) / "optimization" / "optimization.json").read_text())
            self.assertEqual(app.session_state.ds_xyz_custom, opt["final_xyz"])
            self.assertEqual(scf.call_args[0][0]["xyz_content"], opt["final_xyz"])
            self.assertTrue(self.has_results(app))
            self.assertTrue(any(c.value.startswith(":material/route: The view holds the optimization path") for c in app.caption))
            self.assertTrue(any(b.label == "Restore starting structure" for b in app.button))
            self.assertFalse(any(b.label == "Compute forces" for b in app.button))
            # Runs of earlier versions have the forces only in the optimization's own file. They are shown all the same.
            results = Path(run["path"]) / "results.json"
            record = dict(json.loads(results.read_text()), forces_Ha_per_Bohr=None, actions=[])
            del record["forces_source"]
            results.write_text(json.dumps(record))
            (results.parent / "forces.csv").unlink()
            app.run()
            self.assertFalse(app.exception, app.exception)
            self.assertFalse(any(b.label == "Compute forces" for b in app.button))
            self.assertTrue(any("From the last step of the geometry optimization" in c.value for c in app.caption))
            self.button(app, "Restore starting structure").click().run()
            self.assertEqual(app.session_state.ds_molecule, "Water")
            self.assertFalse(self.button(app, "Use optimized structure").disabled)


if __name__ == "__main__":
    unittest.main()
