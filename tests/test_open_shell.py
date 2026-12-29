"""Charge, spin states and spin-polarized results: open_shell.py, the workflow with real PyFock and PySCF, and the
Home page and the job runner with a stand-in for the SCF."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

import calculation_workflow
import job_runner
import jobs
import open_shell
import projects
from dft_options import EXAMPLE_MOLECULE_CHOICES, EXAMPLE_MOLECULES, EXAMPLE_SPIN_STATES, OPEN_SHELL_MOLECULES, PYSCF_XC_FUNCTIONALS
from geometry_optimization import build_reproduction_script, run_optimization
from test_home import PAGE, fake_scf
from test_mol_viewer import synthetic_cube
from test_projects import SETTINGS, local_session

WATER = EXAMPLE_MOLECULES["Water"]
STRUCTURES = Path(__file__).resolve().parents[1] / "structures"
needs_pyfock = unittest.skipUnless(open_shell.available(), open_shell.NEEDS)


def spin_state(molecule):
    """The settings of an example's charge and spin state, as the Home page makes them."""
    fields = {"charge": 0, "spin": "auto", "moments": "", **EXAMPLE_SPIN_STATES.get(molecule, {})}
    xyz = OPEN_SHELL_MOLECULES[molecule]
    numbers = open_shell.atomic_numbers(xyz)
    multiplicity, polarized = open_shell.resolve(fields["spin"], numbers, fields["charge"])
    return dict(xyz_content=xyz, charge=fields["charge"], multiplicity=multiplicity, spin_polarized=polarized,
                atomic_moments=open_shell.parse_moments(fields["moments"], len(numbers)), level_shift=0.0, damping=0.0)


def settings_for(molecule, **changes):
    return {**SETTINGS, "conv_crit": 1e-7, "max_iterations": 50, "ncores": 2, **spin_state(molecule), **changes}


def fake_spin_scf(settings, start_dmat=None):
    """The result of a spin-polarized SCF (a closed shell for the settings of one) without PyFock."""
    if not settings.get("spin_polarized"):
        return fake_scf(settings)
    numbers = open_shell.atomic_numbers(settings["xyz_content"])
    count, multiplicity = open_shell.electrons(numbers, settings["charge"]), settings["multiplicity"] or 3
    nbeta = (count - multiplicity + 1) // 2
    nalpha, size = count - nbeta, count - nbeta + 2
    result = fake_scf(settings)
    levels = np.linspace(-20.0, -0.3, nalpha)
    dft = result["dft"]
    dft.mo_energies = dft.mo_occupations = None
    dft.nalpha, dft.nbeta, dft.S2 = nalpha, nbeta, open_shell.ideal_spin_square(multiplicity) + 0.01
    dft.mo_energies_alpha = np.append(levels, [0.1, 0.4])
    dft.mo_energies_beta = np.append(levels + 0.05, [0.2, 0.5])
    dft.mo_occupations_alpha = np.array([1.0] * nalpha + [0.0] * (size - nalpha))
    dft.mo_occupations_beta = np.array([1.0] * nbeta + [0.0] * (size - nbeta))
    dft.mo_coefficients_alpha, dft.mo_coefficients_beta, dft.sao = np.eye(size), 2.0 * np.eye(size), True
    dft.atomic_charges = np.zeros(len(numbers))
    dft.atomic_spin_populations = np.full(len(numbers), (multiplicity - 1) / len(numbers))
    result.update(dmat=3.0 * np.eye(size), dmat_spins=(2.0 * np.eye(size), np.eye(size)))
    result["basis"].bfs_nao = size
    return result


def polarized_dft(alpha, beta, occupied):
    """A DFT object with only the orbitals: energies of both spins and how many of each are occupied."""
    return SimpleNamespace(nalpha=occupied[0], nbeta=occupied[1], mo_energies=None, mo_occupations=None,
                           mo_energies_alpha=np.array(alpha), mo_energies_beta=np.array(beta),
                           mo_occupations_alpha=(np.arange(len(alpha)) < occupied[0]).astype(float),
                           mo_occupations_beta=(np.arange(len(beta)) < occupied[1]).astype(float))


@needs_pyfock
class SpinStateTest(unittest.TestCase):
    def test_menu_offers_the_multiplicities_the_electrons_allow(self):
        water = open_shell.atomic_numbers(WATER)
        self.assertEqual(open_shell.choices(water), ["auto", "3", "5", "7", "9", "1u", "free"])
        self.assertEqual(open_shell.choices(water, 1), ["auto", "4", "6", "8", "10", "free"])
        self.assertEqual(open_shell.choices([1]), ["auto", "free"])  # one electron: nothing but a doublet
        self.assertEqual(open_shell.choices([1], 1), ["auto"])       # and none at all
        self.assertEqual(open_shell.choice_label("auto", water), "Automatic: singlet")
        self.assertEqual(open_shell.choice_label("auto", water, 1), "Automatic: doublet")
        self.assertEqual(open_shell.choice_label("3", water), "Triplet")

    def test_automatic_is_a_singlet_a_doublet_or_the_ground_state_of_an_atom(self):
        self.assertEqual(open_shell.resolve("auto", [8, 1, 1]), (1, False))
        self.assertEqual(open_shell.resolve("auto", [8, 1, 1], 1), (2, True))
        self.assertEqual(open_shell.resolve("auto", [7]), (4, True))
        self.assertEqual(open_shell.resolve("auto", [10]), (1, False))
        self.assertEqual(open_shell.resolve("1u", [1, 1]), (1, True))
        self.assertEqual(open_shell.resolve("free", [8, 8]), (None, True))

    def test_settings_give_back_the_menu_entry(self):
        for molecule in OPEN_SHELL_MOLECULES:
            settings = spin_state(molecule)
            fields = open_shell.fields(settings)
            self.assertEqual(fields["spin"], EXAMPLE_SPIN_STATES.get(molecule, {}).get("spin", "auto"), molecule)
            self.assertEqual(fields["charge"], settings["charge"])
            self.assertEqual(open_shell.parse_moments(fields["moments"], len(open_shell.atomic_numbers(settings["xyz_content"]))),
                             settings["atomic_moments"])
        self.assertEqual(open_shell.fields({"xyz_content": WATER}), {"charge": 0, "spin": "auto", "moments": ""})  # saved before
        self.assertEqual(open_shell.fields({}), {"charge": 0, "spin": "auto", "moments": ""})

    def test_starting_moments(self):
        self.assertIsNone(open_shell.parse_moments("  ", 3))
        self.assertEqual(open_shell.parse_moments("1, -1", 2), [1.0, -1.0])
        self.assertEqual(open_shell.parse_moments("1:1 4:-1.5", 4), [1.0, 0.0, 0.0, -1.5])
        for text, natoms, message in (("1, -1", 3, "2 numbers for 3 atoms"), ("5:1", 3, "no atom 5"), ("up, down", 2, "one number per atom"),
                                      ("nan, 1", 2, "finite")):
            with self.assertRaisesRegex(ValueError, message):
                open_shell.parse_moments(text, natoms)

    def test_impossible_states_are_refused_before_the_scf(self):
        for settings, message in ((dict(xyz_content=WATER, charge=1), "odd number of electrons"),
                                  (dict(xyz_content=WATER, multiplicity=2, spin_polarized=True), "doublet is not possible with 10"),
                                  (dict(xyz_content=WATER, multiplicity=13, spin_polarized=True), "not possible"),
                                  (dict(xyz_content=WATER, charge=10), "No electrons")):
            with self.assertRaisesRegex(ValueError, message):
                open_shell.check(settings)
        with patch("open_shell.available", return_value=False), self.assertRaisesRegex(ValueError, "0.2.9"):
            open_shell.check(settings_for("Methyl radical"))

    def test_only_what_differs_from_a_neutral_closed_shell_is_passed_on(self):
        closed = dict(SETTINGS, **open_shell.DEFAULTS)
        self.assertEqual(open_shell.mol_options(closed), {})
        self.assertEqual(open_shell.dft_options(closed), {})
        self.assertEqual(open_shell.fingerprint(closed), {})
        self.assertEqual(projects.fingerprint(closed), projects.fingerprint(SETTINGS))  # runs saved before still match
        self.assertEqual(projects.fingerprint(SETTINGS), "f99a46c147724301b3d0")
        self.assertEqual(open_shell.mol_options(spin_state("Water cation")), {"charge": 1, "multiplicity": 2})
        self.assertEqual(open_shell.dft_options(spin_state("Water cation")), {})
        self.assertEqual(open_shell.dft_options(spin_state("Stretched hydrogen")), {"spin_polarized": True, "atomic_moments": [1.0, -1.0]})
        self.assertEqual(open_shell.mol_options(spin_state("Chromium oxide")), {})
        self.assertEqual(open_shell.dft_options(dict(closed, level_shift=0.3, damping=0.2)), {"level_shift": 0.3, "damping": 0.2})

        def with_state(**changes):
            return projects.fingerprint(dict(closed, **changes))
        different = {with_state(), with_state(charge=2), with_state(multiplicity=3, spin_polarized=True), with_state(spin_polarized=True),
                     with_state(spin_polarized=True, atomic_moments=[1.0, -1.0, 0.0]), with_state(level_shift=0.3)}
        self.assertEqual(len(different), 6)

    def test_descriptions(self):
        self.assertEqual(open_shell.describe(SETTINGS), "")
        self.assertEqual(open_shell.describe(spin_state("Water cation")), "charge +1, doublet")
        self.assertEqual(open_shell.describe(dict(charge=-2)), "charge −2")
        self.assertEqual(open_shell.describe(spin_state("Chromium oxide"), 5), "quintet (found by the SCF)")
        self.assertEqual(open_shell.describe(spin_state("Stretched hydrogen")), "spin-polarized singlet")

    def test_examples(self):
        self.assertEqual(EXAMPLE_MOLECULE_CHOICES[-1], "Custom")
        self.assertTrue(set(OPEN_SHELL_MOLECULES) <= set(EXAMPLE_MOLECULE_CHOICES))
        self.assertTrue(set(EXAMPLE_SPIN_STATES) <= set(OPEN_SHELL_MOLECULES))
        files = {path.read_text().strip() for path in STRUCTURES.glob("*.xyz")}
        for molecule, xyz in OPEN_SHELL_MOLECULES.items():
            settings = spin_state(molecule)
            self.assertTrue(settings["spin_polarized"], molecule)
            open_shell.check(settings)
            self.assertIn(xyz.strip(), files, molecule)

    def test_optimization_script_reads_any_title_line(self):
        # ASE's own guess, extended XYZ, turns a number in the title into a key that it cannot write to the trajectory.
        script = build_reproduction_script(
            xyz_content="2\nH2 (LBFGS, 4 cycles, converged)\nH 0 0 0\nH 0 0 0.74\n", optimizer_name="LBFGS", force_convergence=0.05,
            functional="PBE", basis_set="sto-3g", auxiliary_basis="def2-universal-jfit", scf_convergence=1e-7, scf_max_iterations=50,
            use_sao_basis=True, grid_level=3, initial_guess="sano")
        self.assertIn('read("molecule.xyz", format="xyz")', script)


class OrbitalTest(unittest.TestCase):
    def test_frontier_orbitals_of_both_spins(self):
        dft = polarized_dft([-1.0, -0.5, 0.2, 0.3], [-0.9, -0.1, 0.1, 0.4], (2, 1))
        self.assertEqual(open_shell.frontier(dft), ("alpha:1", "beta:1"))
        self.assertAlmostEqual(open_shell.gap(dft), 0.4 * open_shell.HA_TO_EV)
        gaps = open_shell.spin_gaps(dft)
        self.assertAlmostEqual(gaps["alpha"], 0.7 * open_shell.HA_TO_EV)
        self.assertAlmostEqual(gaps["beta"], 0.8 * open_shell.HA_TO_EV)
        labels = open_shell.tags(dft)
        self.assertEqual([labels[f"alpha:{i}"] for i in range(4)], ["HOMO−1", "HOMO", "LUMO", "LUMO+1"])
        self.assertEqual([labels[f"beta:{i}"] for i in range(4)], ["HOMO", "LUMO", "LUMO+1", "LUMO+2"])
        self.assertLess(open_shell.gap(polarized_dft([-1.0, 0.3], [-0.9, 0.1], (2, 0))), 0)  # an occupied level above an empty one
        table = open_shell.orbital_table(dft, minus="-")
        self.assertEqual(list(table["Spin"]), ["alpha"] * 4 + ["beta"] * 4)
        self.assertEqual(table["Label"][0], "HOMO-1")

    def test_a_spin_without_electrons_and_a_system_without_empty_orbitals(self):
        hydrogen = polarized_dft([-0.5, 0.2], [0.1, 0.6], (1, 0))
        self.assertEqual(open_shell.frontier(hydrogen), ("alpha:0", "beta:0"))
        self.assertIsNone(open_shell.spin_gaps(hydrogen)["beta"])
        full = polarized_dft([-0.5], [-0.4], (1, 1))
        self.assertEqual(open_shell.frontier(full), (None, None))
        self.assertIsNone(open_shell.gap(full))
        self.assertEqual(set(open_shell.tags(full).values()), {""})

    def test_closed_shell_orbitals_keep_their_plain_numbers(self):
        dft = fake_scf(SETTINGS)["dft"]
        self.assertEqual(open_shell.frontier(dft), (4, 5))
        self.assertEqual(open_shell.orbitals(dft), list(range(7)))
        self.assertIsNone(open_shell.record(dft))
        self.assertNotIn("Spin", open_shell.orbital_table(dft))
        self.assertEqual(open_shell.found_multiplicity(dft), 1)

    def test_names_of_surfaces_and_files(self):
        for orbital, name, filename in ((None, "Electron density", "density_40.cube"), ("spin", "Spin density", "spin_density_40.cube"),
                                        (4, "MO 4", "MO_4_40.cube"), ("alpha:4", "α MO 4", "MO_alpha_4_40.cube")):
            self.assertEqual(open_shell.subject_name(orbital), name)
            self.assertEqual(open_shell.cube_filename(orbital, 40), filename)
        self.assertEqual([open_shell.generating(orbital) for orbital in ("spin", "beta:2")],
                         ["Generating the spin density", "Generating β MO 2"])


@needs_pyfock
class PyFockTest(unittest.TestCase):
    """Real calculations in small basis sets."""

    def run_scf(self, settings):
        with contextlib.redirect_stdout(io.StringIO()):
            result = calculation_workflow.run_scf(settings)
        self.assertTrue(result["dft"].converged)
        return result

    def compare(self, result):
        with contextlib.redirect_stdout(io.StringIO()):
            return calculation_workflow.compare_energy(result, PYSCF_XC_FUNCTIONALS)["energy"] - result["energy"]

    def test_triplet_oxygen_agrees_with_pyscf(self):
        result = self.run_scf(settings_for("Oxygen (triplet)", basis_set="6-31G"))
        self.assertEqual(open_shell.found_multiplicity(result["dft"]), 3)
        self.assertFalse(open_shell.contaminated(result["dft"]))
        self.assertLess(abs(self.compare(result)), 2e-6)
        np.testing.assert_allclose(sum(result["dmat_spins"]), result["dmat"])

    def test_methylene_is_a_triplet(self):
        triplet = self.run_scf(settings_for("Methylene (triplet)"))
        # The closed shell oscillates between two solutions without the level shift.
        singlet = self.run_scf(settings_for("Methylene (triplet)", multiplicity=1, spin_polarized=False, level_shift=0.3))
        self.assertGreater(singlet["energy"], triplet["energy"] + 0.01)

    def test_ion_and_hartree_fock(self):
        result = self.run_scf(settings_for("Water cation", xc_functional="HF", auxbasis="def2-universal-jkfit"))
        self.assertEqual((result["dft"].nalpha, result["dft"].nbeta), (5, 4))
        self.assertLess(abs(self.compare(result)), 2e-6)
        hydroxide = "2\nhydroxide\nO 0 0 0\nH 0 0 0.97\n"  # a closed-shell ion
        result = self.run_scf(settings_for("Water cation", xyz_content=hydroxide, charge=-1, multiplicity=1, spin_polarized=False))
        self.assertFalse(open_shell.is_polarized(result["dft"]))
        self.assertLess(abs(self.compare(result)), 2e-6)

    def test_broken_symmetry_singlet(self):
        settings = settings_for("Stretched hydrogen")
        result = self.run_scf(settings)
        dft = result["dft"]
        self.assertEqual(open_shell.found_multiplicity(dft), 1)
        self.assertGreater(dft.S2, 0.9)
        self.assertTrue(open_shell.contaminated(dft))
        self.assertGreater(dft.atomic_spin_populations[0], 0.9)
        self.assertLess(dft.atomic_spin_populations[1], -0.9)
        self.assertLess(abs(self.compare(result)), 2e-6)
        closed = self.run_scf(dict(settings, spin_polarized=False, atomic_moments=None))
        self.assertGreater(closed["energy"], result["energy"] + 0.02)

    def test_spin_density_integrates_to_the_unpaired_electrons(self):
        result = self.run_scf(settings_for("Methyl radical"))
        cube = calculation_workflow.generate_cube
        with contextlib.redirect_stdout(io.StringIO()):
            text = cube(result, open_shell.SPIN_DENSITY, 50)
            orbital = cube(result, "beta:0", 20)
            closed = self.run_scf(dict(SETTINGS, ncores=2))
            with self.assertRaisesRegex(ValueError, "no spin density"):
                cube(closed, open_shell.SPIN_DENSITY, 20)
        self.assertGreater(len(orbital), 1000)
        from mol_viewer import BOHR_TO_ANGSTROM, _parse_cube
        grid = _parse_cube(text)
        volume = abs(np.linalg.det(grid["axes"] / BOHR_TO_ANGSTROM))
        self.assertAlmostEqual(float(grid["values"].sum() * volume), 1.0, delta=0.02)

    def test_level_shift_and_damping_do_not_change_the_energy(self):
        plain = self.run_scf(settings_for("Hydroxyl radical"))
        helped = self.run_scf(settings_for("Hydroxyl radical", level_shift=0.3, damping=0.3))
        self.assertLess(abs(plain["energy"] - helped["energy"]), 1e-6)
        self.assertGreater(helped["dft"].niter, plain["dft"].niter)

    def test_optimization_keeps_the_multiplicity_the_scf_finds(self):
        stretched = "2\nstretched O2\nO 0 0 -0.68\nO 0 0 0.68\n"
        settings = settings_for("Chromium oxide", xyz_content=stretched, optimizer="LBFGS", fmax=0.05, max_cycles=2, use_gpu=False)
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = run_optimization(settings)
        self.assertEqual(outcome["multiplicity"], 3)
        self.assertEqual(outcome["force_method"], "analytical")
        self.assertLess(outcome["records"][-1]["Energy (eV)"], outcome["records"][0]["Energy (eV)"])
        with contextlib.redirect_stdout(io.StringIO()):
            cation = run_optimization(dict(settings, charge=1, multiplicity=2, max_cycles=1))
        self.assertEqual(cation["multiplicity"], 2)
        self.assertGreater(cation["records"][0]["Energy (eV)"], outcome["records"][0]["Energy (eV)"] + 5)  # ionized

    def test_scripts_run_and_give_the_same_energy(self):
        settings = settings_for("Stretched hydrogen", xc_functional="PBE")
        result = self.run_scf(settings)
        result["actions"] = [{"kind": "forces"}, {"kind": "dipole"}, {"kind": "cube", "orbital": "spin", "resolution": 20},
                             {"kind": "cube", "orbital": "alpha:0", "resolution": 20}, {"kind": "cube", "orbital": None, "resolution": 20},
                             {"kind": "comparison", "xc": PYSCF_XC_FUNCTIONALS["PBE"]}]
        scripts = {"input.py": calculation_workflow.build_input_script(result),
                   "optimize.py": build_reproduction_script(
                       xyz_content=settings["xyz_content"], optimizer_name="LBFGS", force_convergence=0.05, functional="PBE",
                       basis_set="sto-3g", auxiliary_basis="def2-universal-jfit", scf_convergence=1e-7, scf_max_iterations=50,
                       use_sao_basis=True, grid_level=3, initial_guess="sano", ncores=2, max_cycles=1, spin=settings)}
        with tempfile.TemporaryDirectory() as folder:
            running = {}
            for name, script in scripts.items():
                place = Path(folder) / name.split(".")[0]
                place.mkdir()
                (place / name).write_text(script)
                running[name] = subprocess.Popen([sys.executable, name], cwd=place, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            output = {}
            for name, process in running.items():
                output[name], errors = process.communicate(timeout=300)
                self.assertEqual(process.returncode, 0, errors)
            for name in ("spin_density_20.cube", "MO_alpha_0_20.cube", "density_20.cube"):
                self.assertTrue((Path(folder) / "input" / name).is_file(), name)
        energies = [float(line.split(":")[1]) for line in output["input.py"].splitlines()
                    if line.startswith(("Total energy (Ha):", "PySCF energy (Ha):"))]
        self.assertEqual(len(energies), 2)
        for energy in energies:
            self.assertAlmostEqual(energy, result["energy"], delta=2e-6)
        self.assertIn("Mulliken spin populations:", output["optimize.py"])


class ScriptTest(unittest.TestCase):
    def test_closed_shell_scripts_do_not_mention_spin(self):
        script = calculation_workflow.build_input_script({"settings": dict(SETTINGS, **open_shell.DEFAULTS), "actions": []})
        self.assertIn('mol = Mol(coordfile="molecule.xyz")\n', script)
        self.assertIn("energy, dmat = dft.scf()", script)
        for word in ("spin", "multiplicity", "alpha", "level_shift", "damping"):
            self.assertNotIn(word, script)

    def test_every_example_and_option_gives_a_valid_script(self):
        for molecule in OPEN_SHELL_MOLECULES:
            settings = settings_for(molecule, level_shift=0.3, damping=0.2)
            actions = [{"kind": "comparison", "xc": "PBE,PBE"}, {"kind": "cube", "orbital": "beta:1", "resolution": 30}]
            for gpu in (False, True):
                script = calculation_workflow.build_input_script({"settings": settings, "actions": actions}, use_gpu=gpu)
                compile(script, molecule, "exec")
                self.assertIn("dft.level_shift = 0.3", script)
                self.assertIn("pyscf_dft.UKS", script)
                self.assertEqual("Spin-polarized calculations run on the CPU" in script, gpu)
        script = calculation_workflow.build_input_script({"settings": settings_for("Water cation"), "actions": []})
        self.assertIn("charge=1, multiplicity=2)", script)


class RunnerTest(unittest.TestCase):
    """job_runner.py with a stand-in for the SCF."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.session = local_session(self.folder.name)
        self.session.__enter__()
        self.project = projects.create_project(projects.projects_root(), "Spin")

    def tearDown(self):
        self.session.__exit__(None, None, None)
        self.folder.cleanup()

    def submit(self, settings, tasks):
        run = self.project.new_run("scf", settings)
        job = jobs.submit(run["path"], "scf", {"settings": settings, "tasks": tasks, "use_gpu": False}, "test", "Spin")
        self.assertEqual(jobs.read_job(run["path"], job)["state"], "done", jobs.read_job(run["path"], job)["error"])
        return Path(run["path"])

    def test_spin_polarized_run_is_saved_and_continued(self):
        settings = settings_for("Oxygen (triplet)", multiplicity=None)  # left to the SCF
        spin_cube = {"kind": "cube", "orbital": "spin", "resolution": 30}
        with patch("calculation_workflow.run_scf", side_effect=fake_spin_scf), \
             patch("calculation_workflow.generate_cube", return_value="cube text"):
            folder = self.submit(settings, [{"kind": "homo_lumo", "resolution": 30}, spin_cube])
        run = projects.read_run(folder)
        self.assertIn("free spin moment", run["title"])
        self.assertEqual((run["summary"]["multiplicity"], run["scf_fingerprint"]), (3, projects.fingerprint(settings)))
        record = json.loads((folder / "results.json").read_text())
        self.assertIsNone(record["mo_energies_Ha"])
        self.assertEqual((record["spin"]["nalpha"], record["spin"]["nbeta"]), (9, 7))
        self.assertEqual((record["homo_index"], record["lumo_index"]), ("alpha:8", "beta:7"))
        self.assertEqual([c["file"] for c in record["cubes"]],
                         ["cubes/MO_alpha_8_30.cube", "cubes/MO_beta_7_30.cube", "cubes/spin_density_30.cube"])
        for name in ("density_matrix_alpha.csv", "density_matrix_beta.csv", "atomic_populations.csv", "orbital_energies.csv"):
            self.assertTrue((folder / name).is_file(), name)
        self.assertEqual(np.load(folder / "density_matrix.npy").shape, (2, 11, 11))

        # Properties later: from the saved files, with both densities; the forces keep the multiplicity that was found.
        with patch("calculation_workflow.run_scf", side_effect=fake_spin_scf) as restart, \
             patch("calculation_workflow.build_system", return_value=(None, None)), \
             patch("calculation_workflow.generate_cube", return_value="cube text") as cube, \
             patch("calculation_workflow.calculate_forces", return_value=np.zeros((2, 3))), \
             patch("calculation_workflow.compare_energy", return_value={"energy": -1.0, "converged": True}) as compare:
            tasks = [{"kind": "cube", "orbital": "beta:3", "resolution": 30}, {"kind": "comparison"}, {"kind": "forces"}]
            job = jobs.submit(folder, "properties", {"tasks": tasks, "ncores": 2}, "test")
        self.assertEqual(jobs.read_job(folder, job)["state"], "done")
        self.assertEqual(json.loads((folder / "results.json").read_text())["errors"], [])
        rebuilt = cube.call_args[0][0]
        np.testing.assert_allclose(rebuilt["dmat"], 3.0 * np.eye(11))
        np.testing.assert_allclose(rebuilt["dmat_spins"][1], np.eye(11))
        np.testing.assert_allclose(rebuilt["dft"].mo_coefficients_beta, 2.0 * np.eye(11))
        np.testing.assert_allclose(compare.call_args[0][0]["dft"].atomic_spin_populations, [1.0, 1.0])
        self.assertEqual(restart.call_args[0][0]["multiplicity"], 3)
        self.assertEqual(restart.call_args.kwargs["start_dmat"].shape, (2, 11, 11))
        self.assertEqual(projects.read_run(folder)["scf_fingerprint"], projects.fingerprint(settings))

    def test_a_closed_shell_has_no_spin_density_to_plot(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_spin_scf), \
             patch("calculation_workflow.generate_cube", return_value="cube text") as cube:
            folder = self.submit(SETTINGS, [{"kind": "cube", "orbital": "spin", "resolution": 30}])
        cube.assert_not_called()
        self.assertEqual(json.loads((folder / "results.json").read_text())["errors"], [])

    @needs_pyfock
    def test_forces_from_the_saved_densities_of_a_real_run(self):
        settings = settings_for("Water cation")
        with contextlib.redirect_stdout(io.StringIO()):
            live = calculation_workflow.run_scf(settings)
            expected = calculation_workflow.calculate_forces(live)
        folder = self.submit(settings, [])
        jobs.submit(folder, "properties", {"tasks": [{"kind": "forces"}, {"kind": "comparison"}], "ncores": 2}, "test")
        record = json.loads((folder / "results.json").read_text())
        self.assertEqual(record["errors"], [])
        np.testing.assert_allclose(record["forces_Ha_per_Bohr"], expected, atol=1e-5)
        self.assertLess(abs(record["pyscf_reference"]["energy"] - record["total_energy_Ha"]), 2e-6)


class PageTest(unittest.TestCase):
    """The Home page with a stand-in for the SCF."""

    def widget(self, widgets, label):
        return next(w for w in widgets if w.label == label)

    def pills(self, app):
        return next(p for p in app.button_group if p.label in ("Also compute after the SCF", "Then compute at the optimized structure"))

    @needs_pyfock
    def test_open_shell_example_from_the_menu_to_the_results(self):
        cube_text, _ = synthetic_cube()
        with patch("calculation_workflow.run_scf", side_effect=fake_spin_scf) as scf, \
             patch("calculation_workflow.generate_cube", return_value=cube_text) as cube, \
             patch("calculation_workflow.calculate_dipole", return_value=np.array([0.0, 0.0, 0.7])):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertNotIn("Spin density", self.pills(app).options)
            self.assertFalse(any("Starting moments" in t.label for t in app.text_input))
            self.widget(app.selectbox, "Molecule").set_value("Water cation").run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(self.widget(app.number_input, "Charge").value, 1)
            self.assertTrue(any("9 electrons (5 α, 4 β)" in c.value for c in app.caption))
            self.pills(app).set_value(["Dipole", "HOMO & LUMO", "Spin density"]).run()
            next(b for b in app.button if b.label == "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            sent = scf.call_args[0][0]
            self.assertEqual((sent["charge"], sent["multiplicity"], sent["spin_polarized"]), (1, 2, True))
            result = app.session_state.ds_result
            self.assertEqual(result["cube_order"], [("alpha:4", 40), ("beta:4", 40), ("spin", 40)])
            self.assertEqual(result["focus"], ["spin", 40])
            metrics = {m.label: m.value for m in app.metric}
            self.assertEqual((metrics["Multiplicity"], metrics["α / β"]), ("2 (doublet)", "5 / 4"))
            self.assertEqual(self.widget(app.selectbox, "Orbital").value, "alpha:4")
            self.assertTrue(any("depends on the origin" in c.value for c in app.caption))
            row = app.session_state.ds_history[0]
            self.assertEqual((row["Charge"], row["Mult."]), (1, 2))
            files = result["archive"][3]
            for name in ("density_matrix_alpha.csv", "density_matrix_beta.csv", "atomic_populations.csv", "cubes/spin_density_40.cube",
                         "cubes/MO_beta_4_40.cube"):
                self.assertIn(name, files)
            self.assertNotIn("density_matrix.csv", files)

            next(b for b in app.button if b.label == "Show spin density").click().run()
            self.assertEqual(cube.call_count, 3)  # it was there already
            # A selected α orbital means nothing to the closed shell that comes next.
            self.widget(app.selectbox, "Molecule").set_value("Water").run()
            next(b for b in app.button if b.label == "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(self.widget(app.selectbox, "Orbital").value, 4)
            self.assertFalse(scf.call_args[0][0]["spin_polarized"])
            self.widget(app.selectbox, "Molecule").set_value("Water cation").run()
            self.assertEqual(self.widget(app.number_input, "Charge").value, 1)  # every molecule keeps its own

    @needs_pyfock
    def test_states_follow_the_charge_and_mistakes_stop_the_run(self):
        app = AppTest.from_file(PAGE).run(timeout=60)

        def run_button():
            return next(b for b in app.button if b.label == "Run SCF")
        self.widget(app.selectbox, "Spin state").set_value("3").run()
        self.widget(app.number_input, "Charge").set_value(1).run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(self.widget(app.selectbox, "Spin state").value, "auto")  # no triplet with nine electrons
        self.widget(app.number_input, "Charge").set_value(0).run()
        self.assertEqual(self.widget(app.selectbox, "Spin state").value, "3")
        moments = next(t for t in app.text_input if "Starting moments" in t.label)
        moments.set_value("1, -1").run()
        self.assertTrue(any("2 numbers for 3 atoms" in c.value for c in app.caption))
        self.assertTrue(run_button().disabled)
        next(t for t in app.text_input if "Starting moments" in t.label).set_value("2 0 0").run()
        self.assertFalse(run_button().disabled)
        self.widget(app.number_input, "Charge").set_value(10).run()
        self.assertTrue(run_button().disabled)
        self.assertTrue(any("No electrons are left" in c.value for c in app.caption))

    def test_with_an_older_pyfock(self):
        with patch("open_shell.available", return_value=False), \
             patch("calculation_workflow.run_scf", side_effect=fake_spin_scf) as scf:
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(app.exception, app.exception)
            self.assertNotIn("Methyl radical", self.widget(app.selectbox, "Molecule").options)
            self.assertTrue(self.widget(app.selectbox, "Spin state").disabled)
            self.assertTrue(self.widget(app.number_input, "Level shift (Ha)").disabled)
            self.widget(app.number_input, "Charge").set_value(1).run()
            self.assertTrue(next(b for b in app.button if b.label == "Run SCF").disabled)
            self.assertTrue(any("0.2.9" in c.value for c in app.caption))
            self.widget(app.number_input, "Charge").set_value(2).run()  # closed-shell ions work there too
            next(b for b in app.button if b.label == "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(scf.call_args[0][0]["charge"], 2)

    @needs_pyfock
    def test_imported_ions_keep_their_charge(self):
        record = {"cid": 1, "title": "Hydronium", "formula": "H3O+", "dimension": "3D", "charge": 1, "natoms": 4,
                  "xyz": "4\nHydronium\nO 0 0 0.1\nH 0 0.94 -0.2\nH 0.81 -0.47 -0.2\nH -0.81 -0.47 -0.2\n"}
        with patch("pubchem.fetch", return_value=record):
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(t for t in app.text_input if t.label == "Compound").set_value("test-hydronium").run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(self.widget(app.number_input, "Charge").value, 1)
            self.assertTrue(any("net charge, +1" in s.value for s in app.success))
            self.assertFalse(next(b for b in app.button if b.label == "Run SCF").disabled)

    @needs_pyfock
    def test_saved_run_brings_its_spin_state_back(self):
        with tempfile.TemporaryDirectory() as folder, local_session(folder), \
             patch("calculation_workflow.run_scf", side_effect=fake_spin_scf), \
             patch("calculation_workflow.generate_cube", return_value=synthetic_cube()[0]):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.widget(app.selectbox, "Molecule").set_value("Stretched hydrogen").run()
            self.pills(app).set_value(["Spin density"]).run()
            next(b for b in app.button if b.label == "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertTrue(any(m.label == "Multiplicity" and m.value == "1 (singlet)" for m in app.metric))
            self.widget(app.selectbox, "Molecule").set_value("Water").run()
            self.assertFalse(any(m.label == "Multiplicity" for m in app.metric))

            import local_mode
            run = projects.Project(projects.load_settings()["last_project"]).runs()[0]

            class State(dict):
                __setattr__ = dict.__setitem__
            with patch.object(local_mode.st, "session_state", State()) as state:
                local_mode.load_run(run)
            self.assertEqual((state["ds_charge_custom"], state["ds_spin_custom"], state["ds_moments_custom"]), (0, "1u", "1, -1"))
            table = local_mode.runs_table([run], 627.5)
            self.assertEqual((table["Charge"][0], table["Mult."][0]), (0, 1))


if __name__ == "__main__":
    unittest.main()
