"""Atomic charges and localized orbitals: analysis.py with real PyFock, the input scripts, the Home page, the job runner and
the version of PyFock that the GUI needs."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

import analysis
import calculation_workflow as workflow
import jobs
import local_mode
import mol_viewer
import open_shell
import projects
from dft_options import EXAMPLE_MOLECULES
from test_home import PAGE, fake_scf
from test_mol_viewer import synthetic_cube
from test_open_shell import fake_spin_scf, settings_for
from test_projects import SETTINGS, local_session

ETHYLENE = """6
Ethylene
C 0.0 0.0 0.6695
C 0.0 0.0 -0.6695
H 0.0 0.9289 1.2321
H 0.0 -0.9289 1.2321
H 0.0 0.9289 -1.2321
H 0.0 -0.9289 -1.2321
"""
SODIUM_FLUORIDE = "2\nNaF\nNa 0 0 0\nF 0 0 1.926\n"
WATER_BONDS = ["O1–H2 σ bond", "O1–H3 σ bond", "Lone pair on O1", "Lone pair on O1"]


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def scf(xyz=EXAMPLE_MOLECULES["Water"], **changes):
    settings = {**SETTINGS, "xyz_content": xyz, "basis_set": "def2-SVP", "ncores": 2, **changes}
    result = quiet(workflow.run_scf, settings)
    result["settings"] = settings
    return result


def labels(entry):
    return [orbital["label"] for orbital in analysis.ordered(entry)]


def fake_charges(result, method):
    natoms = len(open_shell.atomic_numbers(result["settings"]["xyz_content"]))
    values = np.zeros(natoms)
    values[0], values[-1] = -0.4, 0.4
    polarized = result.get("dmat_spins") is not None
    return {"charges": (values * {"mulliken": 1.0, "lowdin": 0.5, "bader": 2.0}[method]).tolist(),
            "spin_populations": [1.0] + [0.0] * (natoms - 1) if polarized else None, "unassigned_electrons": 0.0}


def fake_localize(result, scheme, cores=False):
    spins = [None] if result.get("dmat_spins") is None else ["alpha", "beta"]
    lone_atom = "settings" in result and len(open_shell.atomic_numbers(result["settings"]["xyz_content"])) == 1
    first = 0 if cores else 1
    kinds = [("core", "Core of O1")] * cores + [("bond", "O1–H2 σ bond"), ("lone pair", "Lone pair on O1")]
    orbitals = [{"number": i + 1, "spin": spin, "type": kind, "character": None, "label": label, "atoms": [[0, 1.02]] if lone_atom else [[0, 1.02], [1, 0.2]],
                 "centre_angstrom": [0.0, 0.3 * i, 0.1], "spread_bohr2": 1.5 + i}
                for spin in spins for i, (kind, label) in enumerate(kinds)]
    return {"scheme": scheme, "cores": bool(cores), "converged": scheme != "edmiston_ruedenberg",
            "ranges": [[spin, first, first + len(kinds)] for spin in spins], "orbitals": orbitals,
            "coefficients": {spin: np.eye(7)[:, :len(kinds)] for spin in spins}}


class ChargesTest(unittest.TestCase):
    def test_every_method_adds_up_and_has_the_right_sign(self):
        water = scf()
        for method in analysis.CHARGE_METHODS:
            with self.subTest(method):
                found = quiet(analysis.calculate_charges, water, method)
                self.assertAlmostEqual(sum(found["charges"]), 0.0, delta=0.01)
                self.assertLess(found["charges"][0], 0.0)  # oxygen
                self.assertAlmostEqual(found["charges"][1], found["charges"][2], delta=0.01)
                self.assertIsNone(found["spin_populations"])
                json.dumps(found)

    def test_spin_populations_and_the_charge_of_an_ion(self):
        settings = settings_for("Water cation", basis_set="def2-SVP")
        result = quiet(workflow.run_scf, settings)
        for method in analysis.CHARGE_METHODS:
            with self.subTest(method):
                found = quiet(analysis.calculate_charges, result, method)
                self.assertAlmostEqual(sum(found["charges"]), 1.0, delta=0.01)
                self.assertAlmostEqual(sum(found["spin_populations"]), 1.0, delta=0.01)
        self.assertEqual(np.round(quiet(analysis.calculate_charges, result, "mulliken")["charges"], 6).tolist(),
                         np.round(result["dft"].atomic_charges, 6).tolist())

    def test_table_and_words(self):
        charges = {"bader": {"charges": [-1.1, 1.1], "spin_populations": [1.0, 0.0]}, "mulliken": {"charges": [-0.3, 0.3], "spin_populations": [1.0, 0.0]}}
        self.assertEqual(analysis.charges_table(charges, ["O", "H"]).columns.tolist(),
                         ["Atom", "Mulliken charge", "Bader charge", "Mulliken spin population", "Bader spin population"])
        self.assertEqual([analysis.signed(value) for value in (-0.284, 0.284, -0.001)], ["−0.28", "+0.28", "0.00"])
        self.assertEqual(analysis.extreme([-0.4, 0.2, 0.2], ["O1", "H2", "H3"], 1), "**H2, H3** (+0.20 e)")
        self.assertEqual(analysis.extreme([-0.4] + [0.1] * 4, ["C1", "H2", "H3", "H4", "H5"], 1), "**H2 and 3 other atoms** (+0.10 e)")
        self.assertEqual(analysis.extreme([-0.4, 0.2, 0.2], ["O1", "H2", "H3"], -1), "**O1** (−0.40 e)")


class LocalizationTest(unittest.TestCase):
    def check_same_space(self, result, entry):
        """The localized orbitals are orthonormal and span the occupied orbitals they were made from."""
        from pyfock import Integrals
        overlap = Integrals.overlap_mat_symm(result["basis"])
        dft = result["dft"]
        for spin, first, last in entry["ranges"]:
            C, D = entry["coefficients"][spin], np.asarray(getattr(dft, "mo_coefficients" if spin is None else f"mo_coefficients_{spin}"))[:, first:last]
            if dft.sao:
                to_cartesian = result["basis"].cart2sph_basis().T
                C, D = to_cartesian @ C, to_cartesian @ D
            self.assertTrue(np.allclose(C.T @ overlap @ C, np.eye(last - first), atol=1e-6))
            self.assertTrue(np.allclose(C @ C.T, D @ D.T, atol=1e-6))

    def test_water_has_two_bonds_and_two_lone_pairs_with_every_scheme(self):
        for sao in (True, False):
            water = scf(use_sao_basis=sao)
            for scheme in analysis.SCHEMES:
                with self.subTest(scheme=scheme, sao=sao):
                    entry = quiet(analysis.localize, water, scheme)
                    self.assertTrue(entry["converged"])
                    self.assertEqual(sorted(labels(entry)), sorted(WATER_BONDS))
                    self.check_same_space(water, entry)
            entry = quiet(analysis.localize, water, "boys", True)
            self.assertEqual(sorted(labels(entry)), sorted([*WATER_BONDS, "Core of O1"]))
            self.assertEqual(labels(entry)[-1], "Core of O1")
            self.check_same_space(water, entry)

    def test_double_bond_is_sigma_and_pi_or_two_bent_bonds(self):
        ethylene = scf(ETHYLENE)
        self.assertEqual(sorted(l for l in labels(quiet(analysis.localize, ethylene, "pipek_mezey")) if l.startswith("C1–C2")),
                         ["C1–C2 π bond", "C1–C2 σ bond"])
        self.assertEqual([l for l in labels(quiet(analysis.localize, ethylene, "boys")) if l.startswith("C1–C2")], ["C1–C2 bent bond"] * 2)

    def test_inner_shells_that_mix_with_the_valence_are_cores(self):
        entry = quiet(analysis.localize, scf(SODIUM_FLUORIDE), "pipek_mezey")
        self.assertEqual(labels(entry), ["Lone pair on F2"] * 4 + ["Core of Na1"] * 3)

    def test_unpaired_electron_of_a_radical(self):
        result = quiet(workflow.run_scf, settings_for("Methyl radical", basis_set="def2-SVP"))
        entry = quiet(analysis.localize, result, "boys")
        self.assertEqual([(o["spin"], o["label"]) for o in entry["orbitals"] if o["type"] == "unpaired electron"], [("alpha", "Unpaired electron on C1")])
        self.assertEqual(analysis.counts(entry), {"bond": "3 α · 3 β", "unpaired electron": "1 α"})
        self.check_same_space(result, entry)
        cube = workflow.generate_cube(dict(result, localized={"boys": entry}), "lmo:boys:alpha:4", 30)
        self.assertGreater(len(cube), 30 ** 3)

    def test_choices_for_atoms_and_equal_atoms(self):
        self.assertEqual(analysis.scheme_for("pipek_mezey", 1), "boys")
        self.assertEqual(analysis.scheme_for("pipek_mezey", 2), "pipek_mezey")
        self.assertIn("single atom", analysis.scheme_note("pipek_mezey", False, [7]))
        self.assertIn("equal atoms", analysis.scheme_note("pipek_mezey", False, [7, 7]))
        self.assertIn("cores", analysis.scheme_note("pipek_mezey", True, [8, 1, 1]))
        self.assertIsNone(analysis.scheme_note("pipek_mezey", False, [8, 1, 1]))
        self.assertIsNone(analysis.scheme_note("boys", True, [8]))

    def test_an_orbital_that_is_missing_is_explained(self):
        with self.assertRaisesRegex(ValueError, "Boys orbitals have not been computed"):
            analysis.orbital_coefficients({}, "lmo:boys:1")

    def test_names(self):
        for key, spin, number, title, stem in (("boys", None, 3, "Boys 3", "LMO_boys_3"),
                                               ("pipek_mezey", "beta", 12, "Pipek–Mezey β 12", "LMO_pipek_mezey_beta_12"),
                                               ("boys+cores", None, 1, "Boys with cores 1", "LMO_boys_with_cores_1")):
            name = analysis.orbital_id(key, spin, number)
            self.assertEqual(analysis.split_id(name), (key, spin, number))
            self.assertEqual(open_shell.subject_name(name), title)
            self.assertEqual(open_shell.cube_filename(name, 40), f"{stem}_40.cube")
        self.assertFalse(analysis.is_localized("alpha:4") or analysis.is_localized(4) or analysis.is_localized(None))

    def test_coefficients_survive_a_file(self):
        for spins in (None, ("alpha", "beta")):
            entry = fake_localize({"dmat_spins": spins}, "boys")
            with tempfile.TemporaryDirectory() as folder:
                analysis.save_coefficients(Path(folder) / "boys.npz", entry)
                loaded = analysis.load_coefficients(Path(folder) / "boys.npz")
            self.assertEqual(list(loaded), list(entry["coefficients"]))
            for spin in loaded:
                self.assertTrue(np.array_equal(loaded[spin], entry["coefficients"][spin]))

    def test_shares_never_read_more_than_100_percent(self):
        entry = fake_localize({}, "boys")
        self.assertEqual(analysis.atoms_text(entry["orbitals"][0], ["O", "H", "H"]), "O1 100 %, H2 20 %")


class ScriptTest(unittest.TestCase):
    def run_script(self, settings, actions):
        script = workflow.build_input_script({"settings": settings, "actions": actions})
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "input.py").write_text(script)
            done = subprocess.run([sys.executable, "input.py"], cwd=folder, capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            return done.stdout, {path.name: path.read_text() for path in Path(folder).glob("*.cube")}

    def actions(self, result, scheme, cube):
        entry = quiet(analysis.localize, result, scheme)
        return entry, [{"kind": "charges", "method": method} for method in analysis.CHARGE_METHODS] + [
            analysis.localize_action(entry), {"kind": "cube", "orbital": cube, "resolution": 20}]

    def check_cube(self, result, entry, orbital, cubes):
        expected = workflow.generate_cube(dict(result, localized={entry["scheme"]: entry}), orbital, 20)
        name = open_shell.cube_filename(orbital, 20)
        self.assertEqual(len(cubes), 1)
        values, wanted = (mol_viewer._parse_cube(text)["values"] for text in (cubes.get(name) or next(iter(cubes.values())), expected))
        if values @ wanted < 0:
            values = -values  # the sign of an orbital is arbitrary
        self.assertTrue(np.allclose(values, wanted, atol=2e-3))

    def test_closed_shell_script_repeats_the_analysis(self):
        water = scf(conv_crit=1e-8)
        entry, actions = self.actions(water, "pipek_mezey", "lmo:pipek_mezey:4")
        printed, cubes = self.run_script(water["settings"], actions)
        script = workflow.build_input_script({"settings": water["settings"], "actions": actions})
        self.assertEqual(script.count("from pyfock import Charges, Localization, Utils\n"), 1)
        for word in ("Mulliken", "Bader", "Pipek"):
            self.assertIn(word, printed)
        self.check_cube(water, entry, "lmo:pipek_mezey:4", cubes)

    def test_open_shell_script_repeats_the_analysis(self):
        settings = settings_for("Methyl radical", basis_set="def2-SVP", conv_crit=1e-8)
        result = quiet(workflow.run_scf, settings)
        entry, actions = self.actions(result, "boys", "lmo:boys:alpha:4")
        _, cubes = self.run_script(settings, actions)
        self.check_cube(result, entry, "lmo:boys:alpha:4", cubes)


class PageTest(unittest.TestCase):
    def setUp(self):
        cube, _ = synthetic_cube()
        self.mocks = {}
        for name, options in {"calculation_workflow.run_scf": {"side_effect": fake_spin_scf},
                              "calculation_workflow.generate_cube": {"return_value": cube},
                              "analysis.calculate_charges": {"side_effect": fake_charges},
                              "analysis.localize": {"side_effect": fake_localize}}.items():
            patcher = patch(name, **options)
            self.mocks[name.split(".")[1]] = patcher.start()
            self.addCleanup(patcher.stop)

    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def widget(self, widgets, label):
        return next(w for w in widgets if w.label == label)

    def run_scf(self, also=()):
        app = AppTest.from_file(PAGE).run(timeout=60)
        self.widget(app.button_group, "Also compute after the SCF").set_value(list(also)).run()
        self.button(app, "Run SCF").click().run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_in_the_same_run_and_recorded_everywhere(self):
        with patch("mol_viewer.scene") as scene:
            app = self.run_scf(["Charges", "Bonds & lone pairs"])
            layers = {layer["id"]: layer for layer in scene.call_args.kwargs["layers"]}
        result = app.session_state.ds_result
        self.assertEqual(list(result["charges"]), ["mulliken", "lowdin", "bader"])
        self.assertEqual(list(result["localized"]), ["pipek_mezey"])
        self.assertEqual([label["text"] for label in layers["charges"]["labels"]], ["−0.40", "0.00", "+0.40"])
        self.assertEqual([label["text"] for label in layers["centres"]["labels"]], ["1", "2"])
        self.assertEqual(app.session_state.ds_history[-1]["Analysis"], "Charges: Mulliken, Löwdin, Bader · Orbitals: Pipek–Mezey")
        self.assertIn("Calculating Bader charges", result["log"])
        self.assertIn("Localizing the orbitals (Pipek–Mezey)", result["log"])
        self.assertEqual({m.label: m.value for m in app.metric if m.label in ("Bonds", "Lone pairs")}, {"Bonds": "1", "Lone pairs": "1"})

        _, folder, data, names = result["archive"]
        self.assertLess({"atomic_charges.csv", "localized_orbitals/pipek_mezey.csv", "localized_orbitals/pipek_mezey_coefficients.csv"}, set(names))
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            saved = json.loads(archive.read(f"{folder}/results.json"))
            self.assertIn("Mulliken charge,Löwdin charge,Bader charge", archive.read(f"{folder}/atomic_charges.csv").decode())
            script = archive.read(f"{folder}/input.py").decode()
        self.assertEqual(saved["atomic_charges"]["bader"]["charges"], [-0.8, 0.0, 0.8])
        self.assertEqual([o["label"] for o in saved["localized_orbitals"]["pipek_mezey"]["orbitals"]], ["O1–H2 σ bond", "Lone pair on O1"])
        self.assertNotIn("coefficients", saved["localized_orbitals"]["pipek_mezey"])
        self.assertIn("bader_charges = Charges.bader(mol, basis, dmat, ncores=ncores)", script)
        self.assertIn("Localization.pipek_mezey(mol, basis, dft.mo_coefficients[:, 1:3], ncores=ncores)", script)

    def test_later_from_the_tabs_without_another_scf(self):
        app = self.run_scf()
        self.widget(app.button_group, "Methods").set_value(["bader"]).run()
        self.button(app, "Compute charges").click().run()
        self.assertEqual(list(app.session_state.ds_result["charges"]), ["bader"])
        self.button(app, "Add Mulliken").click().run()
        self.assertEqual([b.label for b in app.button if b.label.startswith("Add ")], ["Add Löwdin"])
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(self.widget(app.radio, "Show in the chart and the 3D view").value, "mulliken")
        self.widget(app.radio, "Show in the chart and the 3D view").set_value("bader").run()
        self.assertTrue(any(m.value.startswith("Most negative: **O1** (−0.80 e)") for m in app.markdown))

        self.button(app, "Find bonds and lone pairs").click().run()
        self.widget(app.radio, "How to localize").set_value("boys").run()
        self.assertTrue(any("Already computed: Pipek–Mezey" in c.value for c in app.caption))
        self.widget(app.toggle, "Include the core orbitals").set_value(True).run()
        self.button(app, "Find bonds and lone pairs").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(list(app.session_state.ds_result["localized"]), ["pipek_mezey", "boys+cores"])
        self.button(app, "Draw all 2").click().run()  # without the core
        self.assertEqual(app.session_state.ds_result["cube_order"], [("lmo:boys+cores:3", 40), ("lmo:boys+cores:2", 40)])
        self.assertEqual(self.mocks["run_scf"].call_count, 1)
        self.assertEqual(self.mocks["calculate_charges"].call_count, 2)
        self.assertEqual(self.mocks["localize"].call_count, 2)
        self.widget(app.radio, "How to localize").set_value("edmiston_ruedenberg").run()
        self.button(app, "Find bonds and lone pairs").click().run()
        self.assertTrue(any("did not converge" in w.value for w in app.warning))

    def test_selecting_a_row_draws_that_orbital(self):
        app = self.run_scf(["Bonds & lone pairs"])
        # The table's key is the end of its id; which attributes of the session state a test sees depends on Streamlit's version.
        ids = [frame.proto.id for frame in app.dataframe if "ds_loc_table_" in frame.proto.id]
        self.assertEqual(len(ids), 1)
        key = ids[0][ids[0].index("ds_loc_table_"):]
        source = Path(PAGE).read_text()
        body = source[source.index("def draw_localized("):source.index("def queue_run(")]
        queued = []
        state = {key: {"selection": {"rows": [1]}}}
        space = {"st": SimpleNamespace(session_state=state), "queue": lambda *tasks: queued.extend(tasks)}
        exec(body, space)
        space["draw_localized"](key, ["lmo:boys:2", "lmo:boys:1"])
        self.assertEqual(queued, [{"kind": "cube", "orbital": "lmo:boys:1"}])
        state[key] = {"selection": {"rows": []}}
        space["draw_localized"](key, ["lmo:boys:2", "lmo:boys:1"])
        self.assertEqual(len(queued), 1)

    def test_open_shell(self):
        app = AppTest.from_file(PAGE).run(timeout=60)
        self.widget(app.selectbox, "Molecule").set_value("Methyl radical").run()
        self.widget(app.button_group, "Also compute after the SCF").set_value(["Charges", "Bonds & lone pairs"]).run()
        self.button(app, "Run SCF").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual({m.label: m.value for m in app.metric if m.label == "Bonds"}, {"Bonds": "1 α · 1 β"})
        self.assertTrue(any("Mulliken spin population" in frame.value.columns for frame in app.dataframe))
        self.assertIn("(dmat_alpha, dmat_beta)", workflow.build_input_script(app.session_state.ds_result))

    def test_a_single_atom_uses_boys(self):
        app = AppTest.from_file(PAGE).run(timeout=60)
        self.widget(app.selectbox, "Molecule").set_value("Nitrogen atom").run()
        self.widget(app.button_group, "Also compute after the SCF").set_value(["Bonds & lone pairs"]).run()
        self.button(app, "Run SCF").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(list(app.session_state.ds_result["localized"]), ["boys"])
        self.assertIn("Bonds", {m.label for m in app.metric})  # shown although Pipek-Mezey is selected

    def test_many_small_surfaces_and_the_one_in_focus_reach_the_viewer(self):
        source = Path(PAGE).read_text()
        body = source[source.index("def viewer_surfaces("):source.index("# The charges and the localized orbitals that the page shows")]
        space = {"MAX_VIEWER_SURFACES": 6, "MAX_VIEWER_POINTS": 1_500_000}
        exec(body, space)
        small, large = [(i, 40) for i in range(30)], [(i, 120) for i in range(30)]
        self.assertEqual(space["viewer_surfaces"]({"cube_order": small}, None), small[-23:])
        self.assertEqual(space["viewer_surfaces"]({"cube_order": large}, (0, 120)), [large[0], *large[-5:]])


class RunnerTest(unittest.TestCase):
    """Local mode: files of a run, and more analysis of a finished run."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        session = local_session(self.folder.name)
        session.__enter__()
        self.addCleanup(session.__exit__, None, None, None)
        self.project = projects.create_project(projects.projects_root(), "Water")

    def submit(self, run, kind, tasks, **spec):
        jobs.submit(run["path"], kind, {"tasks": tasks, "use_gpu": False, **spec}, kind, "Water")
        return projects.read_run(run["path"]), json.loads((Path(run["path"]) / "results.json").read_text())

    def test_real_calculation_then_more_from_the_saved_files(self):
        settings = {**SETTINGS, "basis_set": "def2-SVP"}
        run = self.project.new_run("scf", settings)
        with contextlib.redirect_stdout(io.StringIO()):
            run, record = self.submit(run, "scf", [{"kind": "charges", "method": "mulliken"}, {"kind": "localize", "scheme": "pipek_mezey", "cores": False}],
                                      settings=settings)
        folder = Path(run["path"])
        self.assertEqual(record["errors"], [])
        self.assertEqual(run["summary"]["analysis"], "Charges: Mulliken · Orbitals: Pipek–Mezey")
        tasks = [{"kind": "charges", "method": "mulliken"}, {"kind": "charges", "method": "bader"}, {"kind": "localize", "scheme": "pipek_mezey", "cores": False},
                 {"kind": "localize", "scheme": "boys", "cores": True}, {"kind": "cube", "orbital": "lmo:pipek_mezey:1", "resolution": 20},
                 {"kind": "cube", "orbital": "lmo:boys+cores:5", "resolution": 20}]
        missing = local_mode.missing_tasks(record, tasks)
        self.assertEqual(missing, [tasks[1], *tasks[3:]])
        self.assertEqual(local_mode._task_names(missing), ["Bader charges", "Boys with cores orbitals", "Pipek–Mezey 1", "Boys with cores 5"])
        self.assertEqual(local_mode._task_names([{"kind": "cube", "orbital": f"lmo:boys:{i}"} for i in range(5)]), ["5 localized orbitals"])
        with patch("calculation_workflow.run_scf", side_effect=AssertionError("the SCF must not run again")), contextlib.redirect_stdout(io.StringIO()):
            run, record = self.submit(run, "properties", missing, ncores=1)
        self.assertEqual(record["errors"], [])
        self.assertEqual(run["summary"]["analysis"], "Charges: Mulliken, Bader · Orbitals: Pipek–Mezey, Boys with cores")
        files = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
        self.assertLess({"atomic_charges.csv", "localized_orbitals/pipek_mezey.csv", "localized_orbitals/pipek_mezey.npz", "localized_orbitals/boys_with_cores.csv",
                         "localized_orbitals/boys_with_cores.npz", "cubes/LMO_pipek_mezey_1_20.cube", "cubes/LMO_boys_with_cores_5_20.cube"}, files)
        self.assertEqual((folder / "atomic_charges.csv").read_text().splitlines()[0], "Atom,Mulliken charge,Bader charge")
        self.assertEqual(sorted(labels(record["localized_orbitals"]["pipek_mezey"])), sorted(WATER_BONDS))
        script = (folder / "input.py").read_text()
        for line in ("Charges.bader(", "localized_boys_with_cores = Localization.boys(", "coefficients = localized_boys_with_cores[:, 4]"):
            self.assertIn(line, script)
        compile(script, "input.py", "exec")
        shown = local_mode.saved_result.__wrapped__(run) if hasattr(local_mode.saved_result, "__wrapped__") else local_mode.saved_result(run)
        self.assertEqual(list(shown["localized"]), ["pipek_mezey", "boys+cores"])
        self.assertEqual(local_mode.runs_table([run], 627.5)["Analysis"].tolist(), [run["summary"]["analysis"]])

    def test_runs_saved_before_these_features(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf):
            run, record = self.submit(self.project.new_run("scf", SETTINGS), "scf", [], settings=SETTINGS)
        for key in ("atomic_charges", "localized_orbitals"):
            record.pop(key)
        projects.write_json(Path(run["path"]) / "results.json", record)
        self.assertEqual(local_mode.saved_result(run)["charges"], {})
        tasks = [{"kind": "charges", "method": "bader"}]
        self.assertEqual(local_mode.missing_tasks(record, tasks), tasks)
        with patch("calculation_workflow.build_system", return_value=(None, None)), patch("analysis.calculate_charges", side_effect=fake_charges):
            run, record = self.submit(run, "properties", tasks, ncores=1)
        self.assertEqual(list(record["atomic_charges"]), ["bader"])

    def test_home_page_shows_a_saved_run(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf), patch("analysis.calculate_charges", side_effect=fake_charges), \
             patch("analysis.localize", side_effect=fake_localize):
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(p for p in app.button_group if p.label == "Also compute after the SCF").set_value(["Charges", "Bonds & lone pairs"]).run()
            next(b for b in app.button if b.label == "Run SCF").click().run()
            app.run()
            self.assertFalse(app.exception, app.exception)
            self.assertIn("Lone pairs", {m.label for m in app.metric})
            self.assertTrue(any(m.value.startswith("Most negative: **O1**") for m in app.markdown))
            self.assertTrue(any("Analysis" in frame.value.columns for frame in app.dataframe))


class RequiredVersionTest(unittest.TestCase):
    def test_an_older_pyfock_is_explained(self):
        for mode, words in (("hosted", "still being updated"), ("local", "Update it in the Python environment")):
            with self.subTest(mode), tempfile.TemporaryDirectory() as folder, local_session(folder), \
                 patch.dict("os.environ", {"PYFOCK_GUI_MODE": mode}), patch("pyfock.__version__", "0.3.0"):
                app = AppTest.from_file(PAGE).run(timeout=60)
                self.assertFalse(app.exception, app.exception)
                self.assertEqual([e.value for e in app.error], ["The PyFock GUI needs PyFock 0.3.1 or newer, but PyFock 0.3.0 is installed."])
                self.assertTrue(any(words in m.value for m in app.markdown))
                self.assertFalse(app.selectbox)  # nothing of the page itself

    def test_newer_versions_and_the_pinned_one_are_accepted(self):
        import gui_common
        required = gui_common._version(gui_common.REQUIRED_PYFOCK)
        for version in ("0.3.1", "0.3.2.dev1", "0.10.0", "1.0"):
            self.assertGreaterEqual(gui_common._version(version), required)
        self.assertLess(gui_common._version("0.2.9"), required)
        environment = (Path(PAGE).parent / "environment.yml").read_text()
        pinned = environment.split("pyfock==", 1)[1].split()[0]
        self.assertGreaterEqual(gui_common._version(pinned), required)

    def test_website_and_docs_are_linked(self):
        app = AppTest.from_file(PAGE).run(timeout=60)
        links = [element.proto.url for element in app.sidebar.get("link_button")]
        self.assertEqual(links, ["https://pyfock.bragitoff.com", "https://pyfock-docs.bragitoff.com"])


if __name__ == "__main__":
    unittest.main()
