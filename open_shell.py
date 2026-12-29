"""Charge, spin state and the orbitals of both spins, shared by the Home page, the job runner and the scripts.

PyFock runs radicals, triplets and other open shells with spin-polarized (unrestricted) Kohn-Sham DFT or
Hartree-Fock since version 0.2.9 (available()). A calculation's settings describe the spin state with

    charge            net charge of the molecule
    multiplicity      2S+1, or None: the SCF finds the number of unpaired electrons
    spin_polarized    False: closed shell; True: alpha and beta electrons have orbitals of their own
    atomic_moments    unpaired electrons per atom in the starting density (negative: beta), or None
    level_shift, damping    help for an SCF that does not converge; they also work for closed shells

Settings saved before these existed are neutral closed shells (DEFAULTS). The page's spin menu stores one of the
strings of choices(): "auto", a multiplicity such as "3", "1u" (a spin-polarized singlet) or "free".

An orbital is named by its index for a closed shell and by "alpha:4" or "beta:4" for a spin-polarized one. As the
subject of a cube file, None is the electron density and "spin" the spin density.
"""
import contextlib
import functools
import importlib.util
import io
import re
from types import SimpleNamespace

import numpy as np

NEEDS = "Spin-polarized calculations need PyFock 0.2.9 or newer (pip install -U pyfock)."
DEFAULTS = {"charge": 0, "multiplicity": 1, "spin_polarized": False, "atomic_moments": None, "level_shift": 0.0, "damping": 0.0}
NAMES = {1: "singlet", 2: "doublet", 3: "triplet", 4: "quartet", 5: "quintet", 6: "sextet", 7: "septet", 8: "octet",
         9: "nonet", 10: "decet"}
MAX_MULTIPLICITY = 10  # the highest one the menu offers
MAX_CHARGE = 10
SPIN_DENSITY = "spin"
SYMBOLS = {"alpha": "α", "beta": "β"}
HA_TO_EV = 27.211386245988


@functools.lru_cache(maxsize=1)
def available():
    """Whether the installed PyFock has spin-polarized calculations."""
    try:
        return importlib.util.find_spec("pyfock.SCF_spin") is not None
    except ImportError:
        return False


def convergence_hint():
    """What to change when an SCF does not converge."""
    return ("Under Advanced, try a level shift of 0.3 Ha, allow more iterations, or add damping (0.3)." if available() else
            "Allow more iterations under Advanced.")


# ---------------------------------------------------------------- the spin state in the settings
def spin_settings(settings):
    """The charge and spin part of a calculation's settings, with the defaults for what is missing."""
    return {key: settings.get(key, default) for key, default in DEFAULTS.items()}


def atomic_numbers(xyz_text):
    from ase.io import read
    return read(io.StringIO(xyz_text.strip() + "\n"), format="xyz").get_atomic_numbers()


def electrons(numbers, charge=0):
    return int(np.sum(numbers)) - int(charge)


def name(multiplicity):
    return NAMES.get(multiplicity, f"multiplicity {multiplicity}")


@functools.lru_cache(maxsize=256)
def _ground_state(number, charge):
    """PyFock's multiplicity of a single atom or ion (Hund's rules)."""
    from pyfock import Mol
    with contextlib.redirect_stdout(io.StringIO()):
        return Mol(atoms=[[int(number), 0.0, 0.0, 0.0]], charge=int(charge)).default_unpaired_electrons()[0] + 1


def default_multiplicity(numbers, charge=0):
    """What PyFock takes without a given spin state: a singlet or doublet, for a single atom its ground state."""
    count = electrons(numbers, charge)
    if len(numbers) == 1 and count > 0 and available():
        return _ground_state(int(numbers[0]), int(charge))
    return count % 2 + 1


def choices(numbers, charge=0):
    """The entries of the spin menu that are possible for this number of electrons."""
    count = electrons(numbers, charge)
    found = ["auto"]
    if count < 1 or not available():
        return found
    default = default_multiplicity(numbers, charge)
    found += [str(m) for m in range(count % 2 + 1, min(count + 1, MAX_MULTIPLICITY) + 1, 2) if m != default]
    if count % 2 == 0:
        found.append("1u")
    return found + ["free"]


def choice_label(choice, numbers, charge=0):
    if choice == "free":
        return "Found by the SCF"
    if choice == "1u":
        return "Singlet, spin-polarized"
    multiplicity = default_multiplicity(numbers, charge) if choice == "auto" else int(choice)
    if choice == "auto":
        return f"Automatic: {name(multiplicity)}"
    label = name(multiplicity) + (", closed shell" if multiplicity == 1 else "")
    return label[0].upper() + label[1:]


def resolve(choice, numbers, charge=0):
    """(multiplicity, spin_polarized) of a menu entry."""
    if choice == "free":
        return None, True
    if choice == "1u":
        return 1, True
    multiplicity = default_multiplicity(numbers, charge) if choice == "auto" else int(choice)
    return multiplicity, multiplicity > 1


def choice_of(settings):
    """The menu entry that gives these settings (the reverse of resolve)."""
    spin = spin_settings(settings)
    if spin["multiplicity"] is None:
        return "free"
    if spin["multiplicity"] == 1 and spin["spin_polarized"]:
        return "1u"
    default = default_multiplicity(atomic_numbers(settings["xyz_content"]), spin["charge"])
    return "auto" if spin["multiplicity"] == default else str(spin["multiplicity"])


def parse_moments(text, natoms):
    """Starting moments from "1, -1" (one number per atom) or "1:1 4:-1" (atom:moment, 0 for the others); None if empty."""
    parts = [part for part in re.split(r"[\s,;]+", (text or "").strip()) if part]
    if not parts:
        return None
    try:
        if any(":" in part for part in parts):
            moments = [0.0] * natoms
            for part in parts:
                atom, moment = part.split(":")
                if not 1 <= int(atom) <= natoms:
                    raise IndexError(atom)
                moments[int(atom) - 1] = float(moment)
        else:
            moments = [float(part) for part in parts]
    except IndexError as exc:
        raise ValueError(f"Starting moments: there is no atom {exc} (the molecule has {natoms}).") from None
    except ValueError:
        raise ValueError("Starting moments: enter one number per atom, such as 1, -1, or atom:moment pairs, such as 1:1 4:-1.") from None
    if len(moments) != natoms:
        raise ValueError(f"Starting moments: {len(moments)} number{'s' if len(moments) != 1 else ''} for {natoms} "
                         f"atom{'s' if natoms != 1 else ''}. Enter one per atom, or atom:moment pairs, such as 1:1 4:-1.")
    if not np.all(np.isfinite(moments)):
        raise ValueError("Starting moments must be finite numbers.")
    return moments


def moments_text(moments):
    return "" if not moments else ", ".join(f"{moment:g}" for moment in moments)


def fields(settings):
    """The page's charge field, spin menu entry and starting moments that give these settings."""
    spin = spin_settings(settings)
    try:
        choice = choice_of(settings)
    except Exception:  # an unreadable structure: the page says what is wrong with it
        choice = "auto"
    return {"charge": int(spin["charge"]), "spin": choice, "moments": moments_text(spin["atomic_moments"])}


def check(settings):
    """Raise a ValueError that says what to change when the settings' charge and spin state cannot be calculated."""
    spin = spin_settings(settings)
    count = electrons(atomic_numbers(settings["xyz_content"]), spin["charge"])
    if count < 1:
        raise ValueError(f"No electrons are left at the charge {spin['charge']:+d}.")
    if not spin["spin_polarized"]:
        if count % 2:
            raise ValueError(f"This molecule has an odd number of electrons ({count}), so it is not a closed shell. "
                             + ("Choose its spin state, or change its charge." if available() else NEEDS))
        return
    if not available():
        raise ValueError(NEEDS)
    multiplicity = spin["multiplicity"]
    if multiplicity is not None and (multiplicity < 1 or multiplicity - 1 > count or (count - multiplicity + 1) % 2):
        raise ValueError(f"A {name(multiplicity)} is not possible with {count} electrons. Choose another spin state, or change the charge.")


def mol_options(settings):
    """Keyword arguments of pyfock.Mol for the charge and the spin state (only those that are not its defaults)."""
    spin = spin_settings(settings)
    options = {"charge": int(spin["charge"])} if spin["charge"] else {}
    # Without a multiplicity, PyFock gives a single atom its ground state. A version before 0.2.9 has no such option.
    atom = settings["xyz_content"].split(None, 1)[0] == "1" and available()
    if spin["multiplicity"] is not None and (spin["spin_polarized"] or atom):
        options["multiplicity"] = int(spin["multiplicity"])
    return options


def dft_options(settings):
    """Attributes to set on pyfock.DFT (also options of PyFockCalculator) that are not its defaults."""
    spin = spin_settings(settings)
    options = {}
    if spin["spin_polarized"]:
        if spin["multiplicity"] in (None, 1):  # otherwise the unpaired electrons already make it spin-polarized
            options["spin_polarized"] = True
        if spin["atomic_moments"]:
            options["atomic_moments"] = [float(moment) for moment in spin["atomic_moments"]]
    for key in ("level_shift", "damping"):
        if spin[key]:
            options[key] = float(spin[key])
    return options


def fingerprint(settings):
    """What of this changes the result; empty for a neutral closed shell, so that runs saved before still match."""
    spin = spin_settings(settings)
    changed = {"charge": int(spin["charge"])} if spin["charge"] else {}
    if spin["spin_polarized"]:
        changed.update(spin_polarized=True, multiplicity=spin["multiplicity"], atomic_moments=spin["atomic_moments"] or None)
    changed.update({key: float(spin[key]) for key in ("level_shift", "damping") if spin[key]})
    return changed


def with_multiplicity(settings, multiplicity):
    """The settings with the multiplicity that the SCF found (unchanged when it was given)."""
    if multiplicity is None or spin_settings(settings)["multiplicity"] is not None:
        return dict(settings)
    return dict(settings, multiplicity=int(multiplicity))


def charge_text(charge):
    return "" if not charge else f"{'+' if charge > 0 else '−'}{abs(int(charge))}"


def describe(settings, multiplicity=None):
    """The charge and spin state in a few words, "" for a neutral closed shell. multiplicity: the one the SCF found."""
    spin = spin_settings(settings)
    words = [f"charge {charge_text(spin['charge'])}"] if spin["charge"] else []
    if spin["spin_polarized"]:
        if spin["multiplicity"] is None:
            words.append("free spin moment" if multiplicity is None else f"{name(multiplicity)} (found by the SCF)")
        else:
            words.append("spin-polarized singlet" if spin["multiplicity"] == 1 else name(spin["multiplicity"]))
    return ", ".join(words)


# ---------------------------------------------------------------- results of a spin-polarized SCF
def is_polarized(dft):
    return getattr(dft, "nalpha", None) is not None


def found_multiplicity(dft):
    """2S+1 of a finished SCF."""
    return abs(int(dft.nalpha) - int(dft.nbeta)) + 1 if is_polarized(dft) else 1


def ideal_spin_square(multiplicity):
    """S(S+1) of a pure spin state."""
    return 0.25 * (multiplicity - 1) * (multiplicity + 1)


def contaminated(dft):
    """Whether <S^2> is more than 10 % above that of a pure spin state (PyFock's own criterion)."""
    ideal = ideal_spin_square(found_multiplicity(dft))
    return dft.S2 - ideal > 0.1 * max(ideal, 0.75)


RECORD_ORBITALS = ("mo_energies", "mo_occupations")


def record(dft):
    """The spin state, populations and orbitals of a spin-polarized SCF as plain JSON; None for a closed shell."""
    if not is_polarized(dft):
        return None
    data = {"multiplicity": found_multiplicity(dft), "nalpha": int(dft.nalpha), "nbeta": int(dft.nbeta), "S2": float(dft.S2),
            "atomic_charges": [float(q) for q in dft.atomic_charges],
            "atomic_spin_populations": [float(m) for m in dft.atomic_spin_populations]}
    for spin in SYMBOLS:
        for quantity in RECORD_ORBITALS:
            data[f"{quantity}_{spin}"] = np.asarray(getattr(dft, f"{quantity}_{spin}"), dtype=float).tolist()
    return data


def from_record(saved):
    """The part of a saved SCF record (results.json) with its orbitals and spin state, as attributes of a DFT object."""
    spin = saved.get("spin")
    if not spin:
        return SimpleNamespace(nalpha=None, nbeta=None, mo_energies=np.asarray(saved["mo_energies_Ha"], dtype=float),
                               mo_occupations=np.asarray(saved["mo_occupations"], dtype=float))
    dft = SimpleNamespace(mo_energies=None, mo_occupations=None, nalpha=spin["nalpha"], nbeta=spin["nbeta"], S2=spin["S2"],
                          atomic_charges=np.asarray(spin["atomic_charges"]),
                          atomic_spin_populations=np.asarray(spin["atomic_spin_populations"]))
    for channel in SYMBOLS:
        for quantity in RECORD_ORBITALS:
            setattr(dft, f"{quantity}_{channel}", np.asarray(spin[f"{quantity}_{channel}"], dtype=float))
    return dft


# ---------------------------------------------------------------- orbitals
def channels(dft):
    """[(spin, energies, occupations)]: one entry with spin None for a closed shell, else alpha and beta."""
    if not is_polarized(dft):
        return [(None, np.asarray(dft.mo_energies, dtype=float), np.asarray(dft.mo_occupations, dtype=float))]
    return [(spin, np.asarray(getattr(dft, f"mo_energies_{spin}"), dtype=float),
             np.asarray(getattr(dft, f"mo_occupations_{spin}"), dtype=float)) for spin in SYMBOLS]


def orbital_id(spin, index):
    return int(index) if spin is None else f"{spin}:{int(index)}"


def split(orbital):
    """(spin, index) of an orbital; spin is None for a closed shell."""
    if isinstance(orbital, str):
        spin, index = orbital.split(":")
        return spin, int(index)
    return None, int(orbital)


def orbitals(dft):
    """The names of all orbitals, in the order of channels()."""
    return [orbital_id(spin, i) for spin, energies, _ in channels(dft) for i in range(len(energies))]


def energy_of(dft, orbital):
    """Energy of an orbital in Hartree."""
    spin, index = split(orbital)
    return float(next(energies for channel, energies, _ in channels(dft) if channel == spin)[index])


def _occupied_count(occupations):
    occupied = np.where(occupations > 1e-8)[0]
    return int(occupied[-1]) + 1 if len(occupied) else 0


def frontier(dft):
    """The highest occupied and the lowest empty orbital (of both spins together), or (None, None) without such a pair."""
    homos, lumos = [], []
    for spin, energies, occupations in channels(dft):
        count = _occupied_count(occupations)
        if count:
            homos.append((energies[count - 1], orbital_id(spin, count - 1)))
        if count < len(energies):
            lumos.append((energies[count], orbital_id(spin, count)))
    if not homos or not lumos:
        return None, None
    return max(homos, key=lambda pair: pair[0])[1], min(lumos, key=lambda pair: pair[0])[1]


def gap(dft):
    """The HOMO-LUMO gap in eV between the orbitals of frontier(), or None."""
    homo, lumo = frontier(dft)
    return None if homo is None else (energy_of(dft, lumo) - energy_of(dft, homo)) * HA_TO_EV


def spin_gaps(dft):
    """{"alpha": gap in eV or None, "beta": ...} of a spin-polarized calculation."""
    gaps = {}
    for spin, energies, occupations in channels(dft):
        count = _occupied_count(occupations)
        gaps[spin] = (energies[count] - energies[count - 1]) * HA_TO_EV if 0 < count < len(energies) else None
    return gaps


def tags(dft, minus="−"):
    """{orbital: "HOMO", "LUMO+1", ...}, counted within each spin; all "" when there is no HOMO-LUMO pair."""
    named = {}
    pair = frontier(dft)[0] is not None
    for spin, energies, occupations in channels(dft):
        count = _occupied_count(occupations)
        for index in range(len(energies)):
            away = count - 1 - index if index < count else index - count
            text = "HOMO" if index < count else "LUMO"
            named[orbital_id(spin, index)] = (text + (f"{minus if index < count else '+'}{away}" if away else "")) if pair else ""
    return named


def subject_name(orbital):
    """What a cube file shows."""
    if orbital is None:
        return "Electron density"
    if orbital == SPIN_DENSITY:
        return "Spin density"
    spin, index = split(orbital)
    return f"MO {index}" if spin is None else f"{SYMBOLS[spin]} MO {index}"


def generating(orbital):
    """The label of a cube calculation, such as "Generating the spin density" or "Generating α MO 4"."""
    subject = subject_name(orbital)
    return "Generating " + ("the " + subject.lower() if orbital in (None, SPIN_DENSITY) else subject)


def cube_filename(orbital, resolution):
    if orbital is None:
        return f"density_{resolution}.cube"
    if orbital == SPIN_DENSITY:
        return f"spin_density_{resolution}.cube"
    spin, index = split(orbital)
    return f"MO_{index}_{resolution}.cube" if spin is None else f"MO_{spin}_{index}_{resolution}.cube"


def orbital_table(dft, minus="−"):
    """All orbital energies as a table, with a column for the spin when there are two."""
    import pandas as pd
    parts, labels = [], tags(dft, minus)
    for spin, energies, occupations in channels(dft):
        part = pd.DataFrame({
            "Orbital": np.arange(len(energies)),
            "Label": [labels[orbital_id(spin, i)] for i in range(len(energies))],
            "Energy (Ha)": energies, "Energy (eV)": energies * HA_TO_EV, "Occupation": occupations,
        })
        if spin is not None:
            part.insert(0, "Spin", spin)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def population_table(dft, symbols):
    """Mulliken charge and spin population of every atom after a spin-polarized SCF."""
    import pandas as pd
    return pd.DataFrame({"Atom": [f"{symbol}{i + 1}" for i, symbol in enumerate(symbols)],
                         "Mulliken charge": np.asarray(dft.atomic_charges, dtype=float),
                         "Spin population": np.asarray(dft.atomic_spin_populations, dtype=float)})
