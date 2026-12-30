"""Run one queued calculation of a local-mode project: python job_runner.py <run folder> <job id>.

jobs.py starts this in a process of its own. Everything is written into the run folder as soon as
it exists, so the GUI can show progress, and a run that is stopped halfway keeps what it had:

    structure.xyz, input.py          at the start (input.py is rewritten with each new property)
    output.txt                       PyFock's output, line by line as it is printed
    results.json                     energies, orbitals, spin state, convergence, forces, dipole,
                                     atomic charges, localized orbitals
    density_matrix.npy, mo_coefficients.npy, orbital_energies.csv (and density_matrix.csv if small;
                                     of a spin-polarized run, the arrays hold the alpha and the beta part)
    atomic_populations.csv           Mulliken charges and spin populations of a spin-polarized run
    forces.csv, cubes/*.cube         properties, each as soon as it is computed
    atomic_charges.csv               the charges of every atom, one column per method (Mulliken, Löwdin, Bader)
    localized_orbitals/              for each scheme, a table of its orbitals (.csv) and their coefficients (.npz)
    optimization/                    for a geometry optimization: progress.json after every cycle,
                                     then the structures, trajectory, logs and optimization.json
                                     (the forces of its last step also become the run's forces.csv)

A job is one of three kinds: "scf" (SCF, then the properties asked for), "optimize" (a geometry
optimization, then the SCF and properties at the optimized structure) and "properties" (more
properties for a finished run, from its saved density; forces restart the SCF from it).
"""
import numba_kernel_cache  # noqa: F401  (must run before numba/pyfock are imported)

import contextlib
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import analysis
import calculation_workflow
import jobs
import open_shell
import projects

AU_TO_DEBYE = 2.541746473
DENSITY_CSV_LIMIT = 400  # the density matrix is also written as CSV up to this many basis functions


def pyfock_version():
    try:
        import pyfock
        return pyfock.__version__
    except Exception:
        return None


@contextlib.contextmanager
def capture(path, heading=None):
    """Send everything printed into the file at path (appended, line by line, so the GUI can show it live)."""
    with open(path, "a", encoding="utf-8", buffering=1, newline="\n") as handle:
        if heading:
            handle.write(f"\n--- {heading} ---\n")
        with contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            yield handle


def _number(value):
    return None if value is None else float(value)


# ---------------------------------------------------------------- results of an SCF
def scf_record(result):
    """Everything about an SCF that the GUI shows, as plain JSON (results.json)."""
    dft = result["dft"]
    spin = open_shell.record(dft)  # None for a closed shell; otherwise it holds the orbitals of both spins
    homo, lumo = open_shell.frontier(dft)
    settings = result["settings"]
    return {
        "settings": settings,
        "pyfock_version": pyfock_version(),
        "converged": bool(dft.converged), "iterations": int(dft.niter), "wall_time_s": float(result["elapsed"]),
        "ran_on_gpu": bool(result.get("ran_on_gpu")), "gpu_requested": bool(result.get("gpu_requested")),
        "basis_functions": int(result["basis"].bfs_nao), "sao": bool(settings["use_sao_basis"]),
        "total_energy_Ha": float(result["energy"]), "dispersion_energy_Ha": float(result.get("dispersion_energy", 0.0)),
        "energy_components_Ha": {
            "kinetic": _number(getattr(dft, "Kinetic_energy", None)), "nuclear_electron": _number(getattr(dft, "Nuc_energy", None)),
            "coulomb": _number(getattr(dft, "J_energy", None)), "exchange_correlation": _number(getattr(dft, "XC_energy", None)),
            "nuclear_repulsion": _number(getattr(dft, "Nuclear_repulsion_energy", None)),
            "exact_exchange": _number(getattr(dft, "Exx_energy", 0.0)), "ecp": _number(getattr(dft, "ECP_energy", 0.0)),
            "nonlocal_correlation": _number(getattr(dft, "NLC_energy", None) or 0.0),
        },
        "homo_index": homo, "lumo_index": lumo,
        "mo_energies_Ha": None if spin else np.asarray(dft.mo_energies, dtype=float).tolist(),
        "mo_occupations": None if spin else np.asarray(dft.mo_occupations, dtype=float).tolist(),
        "spin": spin,
        "scf_energies_Ha": np.asarray(dft.scf_energies, dtype=float).tolist(),
        "forces_Ha_per_Bohr": None, "dipole_au": None,
        "atomic_charges": {}, "localized_orbitals": {},
        "actions": [], "cubes": [], "errors": [],
    }


def summary(record):
    """The few numbers the project's run list shows (kept in run.json)."""
    spin = record.get("spin")
    info = {
        "energy_Ha": record["total_energy_Ha"], "converged": record["converged"], "iterations": record["iterations"],
        "wall_time_s": record["wall_time_s"], "device": "GPU" if record["ran_on_gpu"] else "CPU",
        "basis_functions": record["basis_functions"],
        "gap_eV": open_shell.gap(open_shell.from_record(record)),
        "multiplicity": spin["multiplicity"] if spin else 1,
    }
    if spin:
        info["S2"] = spin["S2"]
    if record["forces_Ha_per_Bohr"] is not None:
        info["max_force_Ha_per_Bohr"] = float(np.linalg.norm(np.asarray(record["forces_Ha_per_Bohr"]), axis=1).max())
    if record["dipole_au"] is not None:
        info["dipole_D"] = float(np.linalg.norm(record["dipole_au"]) * AU_TO_DEBYE)
    done = analysis.summary(record.get("atomic_charges"), record.get("localized_orbitals"))
    if done:
        info["analysis"] = done
    return info


def write_input_script(run_dir, record, use_gpu):
    script = calculation_workflow.build_input_script({"settings": record["settings"], "actions": record["actions"]},
                                                     use_gpu=use_gpu)
    projects.write_text(Path(run_dir) / "input.py", script)


def save_scf(run_dir, result, record):
    import pandas as pd
    run_dir, dft = Path(run_dir), result["dft"]
    if record["spin"]:
        dmats = {f"_{spin}": dmat for spin, dmat in zip(open_shell.SYMBOLS, result["dmat_spins"])}
        coefficients = [getattr(dft, f"mo_coefficients_{spin}", None) for spin in open_shell.SYMBOLS]
        coefficients = None if any(c is None for c in coefficients) else np.stack(coefficients)
        np.save(run_dir / "density_matrix.npy", np.stack(list(dmats.values())))
        table = open_shell.population_table(dft, _symbols(record))
        projects.write_text(run_dir / "atomic_populations.csv", table.to_csv(index=False))
    else:
        dmats, coefficients = {"": result["dmat"]}, getattr(dft, "mo_coefficients", None)
        np.save(run_dir / "density_matrix.npy", np.asarray(result["dmat"], dtype=float))
    if coefficients is not None:
        np.save(run_dir / "mo_coefficients.npy", np.asarray(coefficients, dtype=float))
    if record["basis_functions"] <= DENSITY_CSV_LIMIT:
        for suffix, dmat in dmats.items():
            projects.write_text(run_dir / f"density_matrix{suffix}.csv", pd.DataFrame(np.asarray(dmat, dtype=float)).to_csv(index=False))
    projects.write_text(run_dir / "orbital_energies.csv", open_shell.orbital_table(dft, minus="-").to_csv(index=False))
    projects.write_json(run_dir / "results.json", record)
    projects.update_run(run_dir, summary=summary(record), pyfock_version=record["pyfock_version"])


# ---------------------------------------------------------------- properties
class Source:
    """What the properties need: the live SCF objects when this job ran the SCF, otherwise objects
    rebuilt from the saved files (forces restart the SCF from the saved density)."""

    def __init__(self, run_dir, record, settings, use_gpu=False, live=None):
        self.run_dir, self.record, self.settings, self.use_gpu = Path(run_dir), record, settings, use_gpu
        self.live, self.partial = live, None

    def get(self, need_scf=False):
        if self.live is not None:
            return self.live
        if need_scf:
            dmat = np.load(self.run_dir / "density_matrix.npy")
            # The spin state that the first SCF found is kept.
            settings = open_shell.with_multiplicity(self.settings, (self.record.get("spin") or {}).get("multiplicity"))
            with capture(self.run_dir / "output.txt", "Restarting the SCF from the saved density (for the forces)"):
                self.live = calculation_workflow.run_scf(dict(settings, use_gpu=self.use_gpu), start_dmat=dmat)
            return self.live
        if self.partial is None:
            mol, basis = calculation_workflow.build_system(self.settings)
            path = self.run_dir / "mo_coefficients.npy"
            coefficients = np.load(path) if path.is_file() else None
            dmat = np.load(self.run_dir / "density_matrix.npy")
            dft = open_shell.from_record(self.record)
            dft.sao = bool(self.settings["use_sao_basis"])
            if self.record.get("spin"):
                for index, spin in enumerate(open_shell.SYMBOLS):
                    setattr(dft, f"mo_coefficients_{spin}", None if coefficients is None else coefficients[index])
            else:
                dft.mo_coefficients = coefficients
            localized = {}
            for key, entry in (self.record.get("localized_orbitals") or {}).items():
                path = self.run_dir / "localized_orbitals" / f"{analysis.file_stem(key)}.npz"
                if path.is_file():
                    localized[key] = dict(entry, coefficients=analysis.load_coefficients(path))
            self.partial = dict(localized=localized, settings=self.settings, mol=mol, basis=basis, dft=dft,
                                dmat=dmat.sum(axis=0) if dmat.ndim == 3 else dmat, dmat_spins=tuple(dmat) if dmat.ndim == 3 else None)
        return self.partial


def _expand(tasks, record):
    out = []
    for task in tasks:
        if task["kind"] == "homo_lumo":
            homo, lumo = record["homo_index"], record["lumo_index"]
            if homo is None:
                record["errors"].append({"task": "homo_lumo", "message": "This system has no HOMO/LUMO pair to plot."})
                continue
            out += [{"kind": "cube", "orbital": orbital, "resolution": task.get("resolution", 40)} for orbital in (homo, lumo)]
        elif task["kind"] == "cube" and task.get("orbital") == open_shell.SPIN_DENSITY and not record.get("spin"):
            continue  # nothing to plot: a closed shell has no spin density
        else:
            out.append(task)
    return out


def _task_key(task):
    if task["kind"] == "cube":
        return f"cube:{task.get('orbital')}:{task.get('resolution')}"
    if task["kind"] == "charges":
        return f"charges:{task['method']}"
    if task["kind"] == "localize":
        return f"localize:{analysis.scheme_key(task['scheme'], task.get('cores'))}"
    return task["kind"]


def _symbols(record):
    return projects._atoms(record["settings"]["xyz_content"]).get_chemical_symbols()


def optimization_forces(run_dir, record):
    """The forces that this run's geometry optimization left at the final structure (None without one)."""
    data = projects.read_json(Path(run_dir) / "optimization" / "optimization.json")
    if not isinstance(data, dict) or not record["converged"]:
        return None
    from geometry_optimization import final_forces
    return final_forces(data, record["total_energy_Ha"], (record.get("spin") or {}).get("multiplicity", 1),
                        record["settings"]["conv_crit"])


def run_properties(run_dir, record, tasks, source, use_gpu):
    """Compute each task, saving it (and results.json) as soon as it is ready. A failure is noted
    in results.json "errors" and the other tasks still run."""
    import pandas as pd
    run_dir = Path(run_dir)
    log = run_dir / "output.txt"
    for task in _expand(tasks, record):
        kind, key = task["kind"], _task_key(task)
        action, label = None, kind
        try:
            if kind == "cube":
                orbital, resolution = task.get("orbital"), int(task.get("resolution", 40))
                name = open_shell.cube_filename(orbital, resolution)
                if any(c["file"] == f"cubes/{name}" for c in record["cubes"]):
                    continue
                label = open_shell.generating(orbital)
                with capture(log, label):
                    text = calculation_workflow.generate_cube(source.get(), orbital, resolution)
                (run_dir / "cubes").mkdir(exist_ok=True)
                projects.write_text(run_dir / "cubes" / name, text)
                record["cubes"].append({"orbital": orbital, "resolution": resolution, "file": f"cubes/{name}"})
                action = {"kind": "cube", "orbital": orbital, "resolution": resolution}
            elif kind == "forces":
                if record["forces_Ha_per_Bohr"] is not None:
                    continue
                label = "Calculating forces"
                if not record["converged"]:
                    raise ValueError("forces need a converged SCF")
                forces = optimization_forces(run_dir, record)
                if forces is not None:
                    record["forces_source"] = "optimization"
                    with capture(log, "Forces"):
                        print("Taken from the last step of the geometry optimization, which calculated them at this structure.")
                else:
                    live = source.get(need_scf=True)
                    with capture(log, label):
                        forces = np.asarray(calculation_workflow.calculate_forces(live), dtype=float)
                record["forces_Ha_per_Bohr"] = forces.tolist()
                symbols = _symbols(record)
                table = pd.DataFrame(forces, columns=["Fx (Ha/Bohr)", "Fy (Ha/Bohr)", "Fz (Ha/Bohr)"])
                table.insert(0, "Atom", [f"{s}{i + 1}" for i, s in enumerate(symbols)])
                table["|F| (Ha/Bohr)"] = np.linalg.norm(forces, axis=1)
                projects.write_text(run_dir / "forces.csv", table.to_csv(index=False))
                action = {"kind": "forces"}
            elif kind == "dipole":
                if record["dipole_au"] is not None:
                    continue
                label = "Calculating the dipole moment"
                with capture(log, label):
                    record["dipole_au"] = np.asarray(calculation_workflow.calculate_dipole(source.get()), dtype=float).tolist()
                action = {"kind": "dipole"}
            elif kind == "charges":
                method, found = task["method"], record.setdefault("atomic_charges", {})
                if method in found:
                    continue
                label = analysis.calculating(task)
                with capture(log, label):
                    found[method] = analysis.calculate_charges(source.get(), method)
                projects.write_text(run_dir / "atomic_charges.csv", analysis.charges_table(found, _symbols(record)).to_csv(index=False))
                action = {"kind": "charges", "method": method}
            elif kind == "localize":
                scheme, cores = task["scheme"], bool(task.get("cores"))
                name, found = analysis.scheme_key(scheme, cores), record.setdefault("localized_orbitals", {})
                if name in found:
                    continue
                label = analysis.calculating(task)
                with capture(log, label):
                    entry = analysis.localize(source.get(), scheme, cores)
                source.get().setdefault("localized", {})[name] = entry  # for their cube files
                folder = run_dir / "localized_orbitals"
                folder.mkdir(exist_ok=True)
                analysis.save_coefficients(folder / f"{analysis.file_stem(name)}.npz", entry)
                projects.write_text(folder / f"{analysis.file_stem(name)}.csv", analysis.orbitals_table(entry, _symbols(record)).to_csv(index=False))
                found.update(analysis.record({name: entry}))
                action = analysis.localize_action(entry)
            else:
                continue
            record["errors"] = [e for e in record["errors"] if e.get("task") != key]
            if action not in record["actions"]:
                record["actions"].append(action)
        except Exception as exc:
            record["errors"] = [e for e in record["errors"] if e.get("task") != key]
            record["errors"].append({"task": key, "message": f"{label} failed: {exc}"})
            with capture(log):
                print(f"{label} failed:\n{traceback.format_exc()}")
        projects.write_json(run_dir / "results.json", record)
        projects.update_run(run_dir, summary=summary(record))
    write_input_script(run_dir, record, use_gpu)


# ---------------------------------------------------------------- the three kinds of job
def scf_job(run_dir, job, settings=None):
    spec = job["spec"]
    settings = dict(settings or spec["settings"])
    gpu = bool(spec.get("use_gpu"))
    run_dir = Path(run_dir)
    projects.write_text(run_dir / "structure.xyz", settings["xyz_content"].strip() + "\n")
    write_input_script(run_dir, {"settings": settings, "actions": []}, gpu)
    with capture(run_dir / "output.txt"):
        result = calculation_workflow.run_scf(dict(settings, use_gpu=gpu))
    result["settings"] = settings  # the GPU choice only changes scripts, not results
    result["gpu_requested"] = gpu
    record = scf_record(result)
    save_scf(run_dir, result, record)
    tasks = list(spec.get("tasks", []))
    if not record["converged"] and any(t["kind"] == "forces" for t in tasks):
        record["errors"].append({"task": "forces", "message": "Forces were skipped: they need a converged SCF."})
        tasks = [t for t in tasks if t["kind"] != "forces"]
    elif optimization_forces(run_dir, record) is not None:
        tasks.insert(0, {"kind": "forces"})  # known already, so saved without being asked for
    run_properties(run_dir, record, tasks, Source(run_dir, record, settings, gpu, live=result), gpu)


def optimize_job(run_dir, job):
    import geometry_optimization
    spec = job["spec"]
    settings, optimizer = dict(spec["settings"]), dict(spec["optimizer"])
    gpu = bool(spec.get("use_gpu"))
    run_dir = Path(run_dir)
    folder = run_dir / "optimization"
    folder.mkdir(exist_ok=True)
    projects.write_text(folder / "start_structure.xyz", settings["xyz_content"].strip() + "\n")
    opt_settings = dict(settings, **optimizer)
    on_gpu = calculation_workflow.use_gpu_for(dict(settings, use_gpu=gpu))

    def write_script(multiplicity=None):
        projects.write_text(folder / "optimize.py", geometry_optimization.build_reproduction_script(
            xyz_content=settings["xyz_content"], optimizer_name=optimizer["optimizer"], force_convergence=optimizer["fmax"],
            functional=settings["xc_functional"], basis_set=settings["basis_set"],
            auxiliary_basis=settings["auxbasis"].strip() or "def2-universal-jfit", scf_convergence=settings["conv_crit"],
            scf_max_iterations=settings["max_iterations"], use_sao_basis=settings["use_sao_basis"],
            grid_level=settings["grid_level"], initial_guess=settings["initial_guess"], ncores=settings["ncores"],
            max_cycles=optimizer["max_cycles"], dispersion=settings["dispersion"], use_gpu=gpu,
            density_fitting=calculation_workflow.density_fitting(settings),
            spin=open_shell.with_multiplicity(settings, multiplicity)))

    write_script()

    def on_step(records):
        projects.write_json(folder / "progress.json", {"records": records, "fmax": optimizer["fmax"],
                                                       "max_cycles": optimizer["max_cycles"]})

    with capture(folder / "output.txt"):
        outcome = geometry_optimization.run_optimization(dict(opt_settings, use_gpu=on_gpu), on_step=on_step)
    write_script(outcome["multiplicity"])  # with the multiplicity that the SCF found, if it was not given
    records = outcome["records"]
    cycles = int(records[-1]["Cycle"])
    name = projects.formula(settings["xyz_content"])
    comment = (f"{name} optimized with PyFock {settings['xc_functional']}/{settings['basis_set']}"
               f"{' + D3' if settings['dispersion'] else ''} ({optimizer['optimizer']}, {cycles} cycles, "
               f"{'converged' if outcome['converged'] else 'not converged'})")
    lines = outcome["optimized_xyz"].splitlines()
    final_xyz = "\n".join([lines[0], comment] + lines[2:]) + "\n"
    projects.write_text(folder / "optimized_structure.xyz", final_xyz)
    projects.write_text(folder / "optimized_structure.extxyz", outcome["optimized_extxyz"])
    projects.write_text(folder / "trajectory.extxyz", outcome["trajectory_extxyz"])
    projects.write_text(folder / "optimizer_log.txt", outcome["optimizer_log"] or "No optimizer log was produced.\n")
    projects.write_json(folder / "optimization.json", {
        "settings": opt_settings, "start_xyz": settings["xyz_content"], "start_choice": spec.get("start_choice", "Custom"),
        "final_xyz": final_xyz, "converged": bool(outcome["converged"]), "elapsed": float(outcome["elapsed"]),
        "basis_functions": int(outcome["basis_functions"]), "force_method": outcome["force_method"],
        "multiplicity": outcome["multiplicity"], "symbols": outcome["symbols"], "records": records, "ran_on_gpu": bool(on_gpu), "gpu_requested": gpu,
        "frames": [{"positions": np.asarray(f["positions"]).tolist(), "energy_ev": float(f["energy_ev"]),
                    "forces_ev": np.asarray(f["forces_ev"]).tolist()} for f in outcome["frames"]],
    })
    scf_settings = dict(settings, xyz_content=final_xyz)
    projects.update_run(run_dir, scf_fingerprint=projects.fingerprint(scf_settings),
                        summary={"cycles": cycles, "optimization_converged": bool(outcome["converged"]),
                                 "optimization_s": float(outcome["elapsed"])})
    scf_job(run_dir, job, settings=scf_settings)


def properties_job(run_dir, job):
    spec = job["spec"]
    run_dir = Path(run_dir)
    record = projects.read_json(run_dir / "results.json")
    if not isinstance(record, dict):
        raise ValueError("This run has no saved SCF result to add properties to.")
    settings = dict(record["settings"], ncores=int(spec.get("ncores") or record["settings"].get("ncores") or 1))
    gpu = bool(spec.get("use_gpu"))
    run_properties(run_dir, record, spec["tasks"], Source(run_dir, record, settings, gpu), gpu)


KINDS = {"scf": scf_job, "optimize": optimize_job, "properties": properties_job}


def run_job(run_dir, job_id):
    run_dir = Path(run_dir)
    job = jobs.read_job(run_dir, job_id)
    if not isinstance(job, dict) or job.get("state") != "queued":
        return False  # cancelled, or already run
    jobs.update_job(run_dir, job_id, state="running", started=projects.now(), pid=os.getpid())
    try:
        KINDS[job["kind"]](run_dir, job)
    except BaseException as exc:
        log = run_dir / ("optimization/output.txt" if job["kind"] == "optimize" and not (run_dir / "output.txt").exists()
                         else "output.txt")
        with contextlib.suppress(Exception), open(log, "a", encoding="utf-8") as handle:
            handle.write("\n--- The calculation failed ---\n" + traceback.format_exc())
        message = str(exc) or type(exc).__name__
        if job["kind"] == "optimize" and not (run_dir / "results.json").exists():
            message = f"Geometry optimization failed: {message}"
        jobs.update_job(run_dir, job_id, state="failed", error=message, finished=projects.now())
        if not isinstance(exc, Exception):
            raise
        return False
    jobs.update_job(run_dir, job_id, state="done", finished=projects.now())
    return True


def main(argv):
    if len(argv) != 3:
        print("usage: python job_runner.py <run folder> <job id>", file=sys.stderr)
        return 2
    run_dir, job_id = Path(argv[1]), argv[2]
    try:
        run_job(run_dir, job_id)
    finally:
        jobs.finished(run_dir, job_id)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
