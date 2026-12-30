"""The Home page ("DFT using PyFock") with PyFock replaced by fakes, so the tests run in seconds."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from calculation_workflow import build_input_script
from dft_options import EXAMPLE_MOLECULES
from geometry_optimization import build_reproduction_script
from test_mol_viewer import synthetic_cube

PAGE = str(Path(__file__).resolve().parents[1] / "Home.py")  # AppTest resolves relative paths against tests/


def fake_scf(settings):
    dft = SimpleNamespace(
        converged=True, niter=3, Kinetic_energy=75.0, Nuc_energy=-198.0, J_energy=46.0, XC_energy=-8.9,
        Nuclear_repulsion_energy=9.1, mo_occupations=np.array([2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0]),
        mo_energies=np.array([-18.6, -0.9, -0.45, -0.3, -0.24, 0.05, 0.2]), scf_energies=[-76.0, -76.3, -76.35],
        xc=settings["xc_functional"], exx_coef=0.25 if settings["xc_functional"] in ("PBE0", "B3LYP") else 0.0, isDF=True,
    )
    dispersion = -0.0012 if settings.get("dispersion") else 0.0
    return dict(settings=dict(settings), dft=dft, mol=None, basis=SimpleNamespace(bfs_nao=7), dmat=np.eye(7),
                energy=-76.35 + dispersion, elapsed=0.02, actions=[], cubes={}, forces=None, dipole=None, charges={}, localized={},
                log="SCF done", dispersion_energy=dispersion, ran_on_gpu=False)


def fake_optimization(settings, on_step=None):
    """Three steps that end with the energy of fake_scf, as a real optimization and the SCF after it agree."""
    from pyfock import Data
    last_energy = fake_scf(settings)["energy"] * Data.au2eVFactor
    start = np.array([[0.0, 0.0, 0.2], [0.0, 0.9, -0.5], [0.0, -0.9, -0.5]])
    final = np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]])
    frames, records = [], []
    for cycle, t in enumerate((0.0, 0.6, 1.0)):
        positions = start + (final - start) * t
        forces = (final - positions) * 2 + 1e-3
        frames.append({"positions": positions, "energy_ev": last_energy + 1 - t, "forces_ev": forces})
        records.append({"Cycle": cycle, "Energy (eV)": last_energy + 1 - t, "Maximum Force (eV/Å)": float(np.linalg.norm(forces, axis=1).max()),
                        "SCF Iterations": 8})
        if on_step:
            on_step(records)
    xyz = "3\nfinal\n" + "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip("OHH", final)) + "\n"
    return {"basis_functions": 7, "converged": True, "elapsed": 1.5, "force_method": "analytical", "frames": frames,
            "multiplicity": settings.get("multiplicity", 1),
            "symbols": ["O", "H", "H"], "records": records, "optimized_xyz": xyz, "optimized_extxyz": "ext",
            "trajectory_extxyz": "traj", "optimizer_log": "LBFGS log"}


class HomePageTest(unittest.TestCase):
    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def archive(self, app):
        import io
        import zipfile
        _, folder, data, _ = app.session_state.ds_result["archive"]
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = [n.split("/", 1)[1] for n in archive.namelist()]
            self.assertTrue(all(n.startswith(folder + "/") for n in archive.namelist()))
            compile(archive.read(f"{folder}/input.py"), "input.py", "exec")
            if f"{folder}/optimization/optimize.py" in archive.namelist():
                compile(archive.read(f"{folder}/optimization/optimize.py"), "optimize.py", "exec")
            json.loads(archive.read(f"{folder}/results.json"))
            readme = archive.read(f"{folder}/README.txt").decode()
            for name in names:
                if not name.startswith("cubes/") and name != "README.txt":
                    self.assertIn(name, readme)
        return names

    def charts(self, app):
        """Every Plotly chart of the page, as its figure's dictionary."""
        return [json.loads(c.proto.spec or c.proto.figure.spec) for c in app.get("plotly_chart")]

    def pills(self, app):
        return next(p for p in app.button_group if p.label in ("Also compute after the SCF", "Then compute at the optimized structure"))

    def test_full_workflow_in_one_view(self):
        cube_text, _ = synthetic_cube()
        with patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("calculation_workflow.calculate_dipole", return_value=np.array([0.0, 0.0, 0.7])) as dipole, \
             patch("calculation_workflow.calculate_forces", return_value=np.array([[0.0, 0.0, 0.02], [0.0, 0.01, -0.01], [0.0, -0.01, -0.01]])) as forces, \
             patch("calculation_workflow.generate_cube", return_value=cube_text) as cube:
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(app.exception)
            self.pills(app).set_value(["Dipole", "HOMO & LUMO"]).run()
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(scf.call_count, 1)
            self.assertNotIn("use_gpu", app.session_state.ds_result["settings"])
            self.assertEqual(dipole.call_count, 1)
            self.assertEqual(cube.call_count, 2)  # HOMO and LUMO
            result = app.session_state.ds_result
            self.assertEqual(result["cube_order"], [(4, 40), (5, 40)])
            self.assertEqual(result["focus"], [5, 40])
            # A click picks the level under it: Plotly takes any point within a marker's size, so the clickable markers are small.
            levels = next(f for f in self.charts(app) if f["layout"].get("clickmode") == "event+select")
            clickable = [t for t in levels["data"] if t.get("hoverinfo") != "skip"]
            self.assertEqual(len(clickable), 1)
            self.assertLessEqual(clickable[0]["marker"]["size"], 6)
            texts = dict(zip(clickable[0]["customdata"], clickable[0]["text"]))
            self.assertEqual(texts, {i: f"MO {i}" for i in range(7)})

            self.button(app, "Compute forces").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(forces.call_count, 1)
            self.button(app, "Density").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(cube.call_count, 3)
            self.button(app, "HOMO & LUMO").click().run()  # already generated: no new cube files
            self.assertEqual(cube.call_count, 3)
            self.assertEqual(scf.call_count, 1)

            kinds = [a["kind"] for a in app.session_state.ds_result["actions"]]
            self.assertEqual(sorted(set(kinds)), ["cube", "dipole", "forces"])
            script = build_input_script(app.session_state.ds_result)
            compile(script, "<download>", "exec")
            for call in ("DFT_Grad(dft)", "get_dipole_moment", "write_density_cube", "write_orbital_cube"):
                self.assertIn(call, script)
            history = app.session_state.ds_history
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["Task"], "SCF")
            self.assertIsNotNone(history[0]["|μ| (D)"])
            self.assertIsNotNone(history[0]["max |F| (Ha/Bohr)"])

            # The Data tab's zip holds every file produced so far
            names = self.archive(app)
            for name in ("README.txt", "input.py", "output.txt", "structure.xyz", "results.json", "density_matrix.csv",
                         "orbital_energies.csv", "forces.csv", "cubes/MO_4_40.cube", "cubes/MO_5_40.cube", "cubes/density_40.cube"):
                self.assertIn(name, names)
            self.assertFalse(any(n.startswith("optimization/") for n in names))
            self.assertTrue(any(b.label == "Download everything (ZIP)" for b in app.get("download_button")))

            next(w for w in app.selectbox if w.label == "Basis set").set_value("6-31G").run()
            self.assertFalse(app.exception)
            self.assertNotIn("ds_result", app.session_state)
            self.assertEqual(len(app.session_state.ds_history), 1)

    def test_failed_scf_shows_error_and_log(self):
        def broken(settings):
            print("partial output")
            raise ValueError("This system has 130 basis functions; the hosted limit is 120.")
        with patch("calculation_workflow.run_scf", side_effect=broken):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("hosted limit is 120" in e.value for e in app.error))
            self.assertNotIn("ds_result", app.session_state)

    def test_hf_and_hybrids_get_analytical_forces(self):
        # PyFock's DFT_Grad covers HF and global hybrids, so they are not held back
        with patch("calculation_workflow.run_scf", side_effect=fake_scf), \
             patch("calculation_workflow.calculate_forces", return_value=np.full((3, 3), 0.01)) as forces:
            app = AppTest.from_file(PAGE).run(timeout=60)
            for functional in ("PBE0", "HF"):
                next(w for w in app.selectbox if w.label == "Functional").set_value(functional).run()
                self.pills(app).set_value(["Forces"]).run()
                self.button(app, "Run SCF").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state.ds_result["settings"]["xc_functional"], functional)
                self.assertIsNotNone(app.session_state.ds_result["forces"])
            self.assertEqual(forces.call_count, 2)
            self.assertFalse(any("numerical forces" in c.value for c in app.caption))

    def test_failed_property_can_retry_without_losing_scf(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("calculation_workflow.calculate_dipole", side_effect=[RuntimeError("temporary failure"), np.zeros(3)]) as dipole:
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.button(app, "Run SCF").click().run()
            self.button(app, "Compute dipole moment").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("temporary failure" in e.value for e in app.error))
            self.assertEqual(app.session_state.ds_result["actions"], [])
            self.button(app, "Compute dipole moment").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(dipole.call_count, 2)
            self.assertEqual(scf.call_count, 1)
            self.assertEqual(app.session_state.ds_result["actions"], [{"kind": "dipole"}])

    def test_arrows_of_negligible_dipoles_and_forces(self):
        """Numerical noise gets no arrow (nor a button for it), and small forces get small arrows."""
        debye, ev_per_ang = 2.541746473, 27.211386245988 / 0.529177210903
        pattern = np.array([[0.0, 0.0, 1.0], [0.0, 0.5, -0.5], [0.0, -0.5, -0.5]])  # the largest force has length 1
        with patch("calculation_workflow.run_scf", side_effect=fake_scf), patch("mol_viewer.scene") as scene:
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.button(app, "Run SCF").click().run()

            def show(**values):
                app.session_state.ds_result.update(values)
                app.run()
                self.assertFalse(app.exception, app.exception)
                layers = {layer["id"]: layer for layer in scene.call_args.kwargs["layers"]}
                return layers, " ".join(c.value for c in app.caption)

            def longest(layers):
                return max(float(np.linalg.norm(a["end"] - a["start"])) for a in layers["forces"]["arrows"])

            # Benzene's dipole, zero by symmetry, as PyFock returns it; then both sides of the cutoff.
            for dipole, drawn in (([-6e-8, -1e-7, -1e-10], False), ([0, 0, 0.0009], False), ([0, 0, 0.0011], True), ([0, 0, 1.8], True)):
                layers, captions = show(dipole=np.array(dipole) / debye)
                self.assertEqual("dipole" in layers, drawn, dipole)
                self.assertEqual("orange μ arrow" in captions, drawn, dipole)
                self.assertEqual("dipole is effectively zero" in captions, not drawn, dipole)

            layers, captions = show(forces=pattern * 0.0009 / ev_per_ang)
            self.assertNotIn("forces", layers)
            self.assertIn("All forces are effectively zero", captions)
            lengths = {}
            for largest in (0.02, 0.1, 5.0):
                layers, captions = show(forces=pattern * largest / ev_per_ang)
                self.assertEqual(len(layers["forces"]["arrows"]), 3)
                self.assertNotIn("All forces are effectively zero", captions)
                lengths[largest] = longest(layers)
            self.assertAlmostEqual(lengths[0.1], lengths[5.0])  # full length from 0.1 eV/Å upward
            self.assertAlmostEqual(lengths[0.02], 0.2 * lengths[5.0])
            # One atom without a force beside others with one: no stray label on it.
            layers, _ = show(forces=np.array([[0, 0, 1.0], [0, 0, -1.0], [0, 1e-5, 0]]) / ev_per_ang)
            self.assertEqual([label["text"] for label in layers["forces"]["labels"]], ["F1", "F2"])

    def test_geometry_optimization_then_properties_at_the_optimized_structure(self):
        with patch("geometry_optimization.run_optimization", side_effect=fake_optimization) as optimize, \
             patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("calculation_workflow.calculate_dipole", return_value=np.array([0.0, 0.0, 0.7])) as dipole:
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(r for r in app.radio if r.label == "Task").set_value("Optimize geometry").run()
            self.assertEqual(next(w for w in app.selectbox if w.label == "Optimizer").value, "LBFGS")
            self.pills(app).set_value(["Dipole"]).run()
            self.button(app, "Optimize geometry").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(optimize.call_count, 1)
            sent = optimize.call_args[0][0]
            self.assertEqual((sent["optimizer"], sent["fmax"], sent["max_cycles"]), ("LBFGS", 0.02, 10))
            self.assertFalse(sent["use_gpu"])
            opt = app.session_state.ds_opt
            # The optimized structure became the molecule, and the SCF and the dipole ran there.
            self.assertEqual(app.session_state.ds_molecule, "Custom")
            self.assertEqual(app.session_state.ds_xyz_custom, opt["final_xyz"])
            self.assertIn("optimized with PyFock LDA/sto-3g", opt["final_xyz"].splitlines()[1])
            self.assertEqual(scf.call_count, 1)
            self.assertEqual(scf.call_args[0][0]["xyz_content"], opt["final_xyz"])
            self.assertEqual(dipole.call_count, 1)
            history = app.session_state.ds_history
            self.assertEqual([row["Task"] for row in history], ["Optimization", "SCF"])
            self.assertAlmostEqual(history[0]["Energy (Ha)"], history[1]["Energy (Ha)"], places=8)  # the same structure and method
            # The force target belongs to the force axis; on the energy axis its label would stretch that axis to 0 eV.
            progress = next(f for f in self.charts(app) if "yaxis2" in f["layout"])
            self.assertEqual([(a["text"], a["yref"]) for a in progress["layout"]["annotations"]], [("force target", "y2")])
            self.assertAlmostEqual(progress["layout"]["annotations"][0]["y"], np.log10(0.02))
            self.assertTrue(any(b.label == "Optimization script" for b in app.get("download_button")))
            names = self.archive(app)  # the SCF ran on the optimized structure, so the optimization is in the zip
            for name in ("optimization/trajectory.extxyz", "optimization/optimized_structure.xyz", "optimization/optimize.py"):
                self.assertIn(name, names)
            compile(build_reproduction_script(
                xyz_content=opt["start_xyz"], optimizer_name="LBFGS", force_convergence=0.02, functional="PBE",
                basis_set="sto-3g", auxiliary_basis="def2-universal-jfit", scf_convergence=1e-6, scf_max_iterations=20,
                use_sao_basis=True, grid_level=3, initial_guess="sano",
                dispersion={"method": "pbe", "version": "d3bj", "atm": False}, use_gpu=True), "<download>", "exec")

            self.button(app, "Restore starting structure").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.ds_molecule, "Water")
            self.assertNotIn("ds_result", app.session_state)  # it belonged to the optimized structure
            self.assertFalse(self.button(app, "Use optimized structure").disabled)
            self.button(app, "Use optimized structure").click().run()
            self.assertEqual(app.session_state.ds_xyz_custom, opt["final_xyz"])

    def test_forces_of_the_optimization_are_shown_without_computing_them_again(self):
        from pyfock import Data
        shift = 0.0

        def scf(settings):
            result = fake_scf(settings)
            return dict(result, energy=result["energy"] + shift)

        def optimize():
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(r for r in app.radio if r.label == "Task").set_value("Optimize geometry").run()
            self.button(app, "Optimize geometry").click().run()
            self.assertFalse(app.exception, app.exception)
            return app, any(b.label == "Compute forces" for b in app.button)

        with patch("geometry_optimization.run_optimization", side_effect=fake_optimization), \
             patch("calculation_workflow.run_scf", side_effect=scf), patch("calculation_workflow.calculate_forces") as calculate:
            app, offered = optimize()
            self.assertFalse(offered)
            result = app.session_state.ds_result
            np.testing.assert_allclose(result["forces"] * Data.au2eVFactor / Data.Bohr2AngsFactor,
                                       app.session_state.ds_opt["frames"][-1]["forces_ev"])
            self.assertEqual(result["actions"], [{"kind": "forces"}])  # so the downloaded script calculates them too
            self.assertAlmostEqual(app.session_state.ds_history[1]["max |F| (Ha/Bohr)"], np.linalg.norm(result["forces"], axis=1).max())
            self.assertTrue(any("From the last step of the geometry optimization" in c.value for c in app.caption))

            # Another functional at the same structure: these forces are not its own.
            next(r for r in app.radio if r.label == "Task").set_value("Single point").run()
            app.selectbox(key="ds_xc").set_value("PBE").run()
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertIsNone(app.session_state.ds_result["forces"])

            shift = -0.01  # the SCF finds another electronic state than the optimization
            app, offered = optimize()
            self.assertTrue(offered)
            self.assertIsNone(app.session_state.ds_result["forces"])
            calculate.assert_not_called()

    def test_functionals_density_fitting_and_the_auxiliary_basis(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf:
            app = AppTest.from_file(PAGE).run(timeout=60)
            options = app.selectbox(key="ds_xc").options
            for label in ("CAM-B3LYP · RS hybrid", "wB97M-V · RS hybrid + VV10", "SCAN · meta-GGA", "TPSSh · Hybrid"):
                self.assertIn(label, options)
            self.assertTrue(app.toggle(key="ds_df").value)

            app.selectbox(key="ds_xc").set_value("wB97M-rV").run()  # exact exchange is fitted too
            self.assertEqual(app.session_state.ds_aux, "def2-universal-jkfit")
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)

            app.selectbox(key="ds_xc").set_value("PBE").run()
            self.assertEqual(app.session_state.ds_aux, "def2-universal-jfit")
            app.text_input(key="ds_aux").set_value("def2-SVP").run()  # typed by the user: stays
            app.selectbox(key="ds_xc").set_value("PBE0").run()
            self.assertEqual(app.session_state.ds_aux, "def2-SVP")

            app.toggle(key="ds_df").set_value(False).run()
            self.assertFalse(app.exception, app.exception)
            self.assertTrue(app.text_input(key="ds_aux").disabled)
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertFalse(scf.call_args[0][0]["density_fitting"])
            self.assertEqual([row["RI"] for row in app.session_state.ds_history], ["on", "off"])
            self.assertTrue(any("no density fitting" in c.value and "Completed calculation" in c.value for c in app.caption))
            self.assertIn("dft.isDF = False", build_input_script(app.session_state.ds_result))

    def test_nonlocal_correlation_is_one_of_the_energy_terms(self):
        def with_nonlocal(settings):
            result = fake_scf(settings)
            result["dft"].NLC_energy = 0.0427
            return result
        with patch("calculation_workflow.run_scf", side_effect=with_nonlocal):
            app = AppTest.from_file(PAGE).run(timeout=60)
            app.selectbox(key="ds_xc").set_value("B97M-V").run()
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertTrue(any("Component" in d.value and "Nonlocal correlation" in list(d.value["Component"]) for d in app.dataframe))

    def test_functional_whose_library_is_missing_here(self):
        needs = lambda name: "pylibxc" if name in ("HSE06", "M11L") else None  # noqa: E731
        with patch("calculation_workflow.functional_needs", side_effect=needs):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.assertFalse(any(o.startswith(("HSE06", "M11L")) for o in app.selectbox(key="ds_xc").options))
            app.session_state["_keep_ds_xc"] = "HSE06"  # a saved run made where pylibxc is installed
            app.run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(app.selectbox(key="ds_xc").value, "HSE06")
            self.assertTrue(any("HSE06 needs pylibxc" in c.value for c in app.caption))
            app.session_state["_keep_ds_xc"] = "no such functional"
            app.run()
            self.assertEqual(app.selectbox(key="ds_xc").value, "LDA")

    def test_gpu_switch_changes_scripts_but_tells_the_run_used_the_cpu(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("calculation_workflow.gpu_status", return_value=(False, "CuPy is not installed")):
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(t for t in app.toggle if t.label == "GPU").set_value(True).run()
            self.assertTrue(any("run on the **CPU**" in c.value for c in app.caption))
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(scf.call_args[0][0]["use_gpu"])
            self.assertNotIn("use_gpu", app.session_state.ds_result["settings"])
            self.assertTrue(any("ran on the **CPU**" in i.value for i in app.info))
            script = next(c for c in app.code if "from pyfock import" in c.value).value
            self.assertIn("use_gpu=True", script)
            compile(script, "<download>", "exec")
            next(t for t in app.toggle if t.label == "GPU").set_value(False).run()
            self.assertIn("ds_result", app.session_state)  # switching the GPU off keeps the results

    def test_d3_dispersion(self):
        with patch("calculation_workflow.run_scf", side_effect=fake_scf) as scf, \
             patch("calculation_workflow.dftd3_available", return_value=True):
            app = AppTest.from_file(PAGE).run(timeout=60)
            # LDA has no D3 parameters: the switch still turns on, says why nothing is added, and adds nothing
            next(t for t in app.toggle if t.label == "D3 dispersion").set_value(True).run()
            self.assertTrue(any("LDA has no D3 parameters" in c.value for c in app.caption))
            self.button(app, "Run SCF").click().run()
            self.assertIsNone(scf.call_args[0][0]["dispersion"])
            # Switching to a functional that has parameters applies D3 without touching the switch again
            next(w for w in app.selectbox if w.label == "Functional").set_value("PBE").run()
            self.assertFalse(any("has no D3 parameters" in c.value for c in app.caption))
            self.button(app, "Run SCF").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(scf.call_args[0][0]["dispersion"], {"method": "pbe", "version": "d3bj", "atm": False})
            self.assertTrue(any(m.label == "D3 dispersion" for m in app.metric))
            script = build_input_script(app.session_state.ds_result)
            self.assertIn("dispersion='pbe'", script)
            compile(script, "<download>", "exec")
            next(w for w in app.selectbox if w.label == "Functional").set_value("M06L").run()  # zero damping only
            self.button(app, "Run SCF").click().run()
            self.assertEqual(scf.call_args[0][0]["dispersion"]["version"], "d3zero")

    def test_d3_needs_the_dftd3_package(self):
        with patch("calculation_workflow.dftd3_available", return_value=False):
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(w for w in app.selectbox if w.label == "Functional").set_value("PBE").run()
            self.assertTrue(next(t for t in app.toggle if t.label == "D3 dispersion").disabled)

    def test_pubchem_import(self):
        record = {"cid": 962, "title": "Water", "formula": "H2O", "dimension": "2D", "charge": 0, "natoms": 3,
                  "xyz": "3\nWater (PubChem CID 962)\nO 0 0 0.1\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n"}
        with patch("pubchem.fetch", return_value=record) as fetch:
            app = AppTest.from_file(PAGE).run(timeout=60)
            next(t for t in app.text_input if t.label == "Compound").set_value("test-water-962").run()  # Enter imports
            self.assertFalse(app.exception)
            fetch.assert_called_once_with("test-water-962", smiles=False)
            self.assertEqual(app.session_state.ds_molecule, "Custom")
            self.assertEqual(app.session_state.ds_xyz_custom, record["xyz"])
            self.assertTrue(any("only a 2D drawing" in w.value for w in app.warning))

    def test_pubchem_error_is_shown(self):
        import pubchem
        with patch("pubchem.fetch", side_effect=pubchem.PubChemError("PubChem found no compound for “zzz”.")):
            app = AppTest.from_file(PAGE).run(timeout=60)
            self.button(app, "Import from PubChem").click().run()  # nothing entered yet
            self.assertTrue(any("Enter a compound name" in e.value for e in app.error))
            next(t for t in app.text_input if t.label == "Compound").set_value("zzz-not-a-compound").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("no compound" in e.value for e in app.error))
            self.assertEqual(app.session_state.ds_molecule, "Water")

    def test_scripts_cover_settings_and_requested_actions(self):
        for functional in ["LDA", "HF", "B3LYP", "PBE0"]:
            for dispersion in (None, {"method": functional.lower(), "version": "d3bj", "atm": True}):
                for gpu in (False, True):
                    result = fake_scf(dict(xyz_content=EXAMPLE_MOLECULES["Water"], basis_set="sto-3g", auxbasis="def2-universal-jfit",
                                           xc_functional=functional, grid_level=3, initial_guess="core", conv_crit=1e-6,
                                           max_iterations=20, ncores=1, use_sao_basis=True, dispersion=dispersion))
                    for action in [None, {"kind": "dipole"}, {"kind": "forces"},
                                   {"kind": "cube", "orbital": 0, "resolution": 30},
                                   {"kind": "cube", "orbital": None, "resolution": 40}]:
                        result["actions"] = [] if action is None else [action]
                        script = build_input_script(result, use_gpu=gpu)
                        compile(script, "<download>", "exec")
                        self.assertEqual("use_gpu=True" in script, gpu)
                        self.assertEqual("dft.dispersion_atm = True" in script, dispersion is not None)


if __name__ == "__main__":
    unittest.main()
