"""Analysis after an SCF: atomic charges, and localized orbitals (bonds, lone pairs and cores).

Both use a finished calculation's density and orbitals and never repeat the SCF. Shared by the Home page, the job
runner and the input scripts; everything returned is plain JSON, except the coefficients of the localized orbitals.

Atomic charges, one entry per method of CHARGE_METHODS:

    {"mulliken": {"charges": [...], "spin_populations": [...] or None, "unassigned_electrons": 0.0}, ...}

Localized orbitals, one entry per scheme() key: "boys", or "boys+cores" when the core orbitals take part:

    {"boys": {"scheme", "cores", "converged", "ranges": [[spin, first, last], ...], "orbitals": [...],
              "coefficients": {spin: array}}}

Every orbital has its number (from 1, as in PyFock's output), its spin (None for a closed shell), the share of it on
each atom, its centre and spread, and what it is in words. As the subject of a cube file it is called
"lmo:boys:3", or "lmo:boys:alpha:3" for a spin-polarized calculation.
"""
import contextlib
import io
import sys

import numpy as np

import open_shell

CHARGES_GUIDE = "guide/charges-and-dipoles.html#atomic-charges"  # pages of the PyFock documentation
LOCALIZATION_GUIDE = "guide/localized-orbitals.html"

CHARGE_METHODS = {"mulliken": "Mulliken", "lowdin": "Löwdin", "bader": "Bader"}
CHARGE_INFO = {
    "mulliken": "Splits the electrons shared by two atoms equally between them. Good for quick trends among similar molecules in one "
                "small basis set.",
    "lowdin": "Counts the electrons in orthogonalized atomic orbitals. Mostly useful to compare with published Löwdin charges in the same "
              "basis set.",
    "bader": "Divides space where the density between two atoms is lowest (QTAIM). Depends little on the basis set; its charges are "
             "larger than the others, which is normal.",
}
BASIS_SENSITIVE = ("mulliken", "lowdin")
LARGE_BASIS_SETS = ("6-31+G", "6-31++G", "def2-TZVP")  # Mulliken and Löwdin charges mean little with these

SCHEMES = {"pipek_mezey": "Pipek–Mezey", "boys": "Boys", "edmiston_ruedenberg": "Edmiston–Ruedenberg"}
SCHEME_INFO = {
    "pipek_mezey": "Keeps σ and π bonds apart: closest to a textbook Lewis structure",
    "boys": "The most compact orbitals: a double bond becomes two equal bent bonds",
    "edmiston_ruedenberg": "Similar to Boys, but based on the electron repulsion; slower, for small molecules",
}
PREFIX = "lmo"
TYPES = ("bond", "lone pair", "unpaired electron", "delocalized", "core")  # the order of the tables
SHARE = 0.15          # an atom belongs to an orbital that has at least this share on it; less is still a lone pair
PURE = 0.90           # share of one angular momentum about the bond axis that makes a bond σ, π or δ (bent bonds: below 0.75)
UNPAIRED, PARTLY = 0.2, 0.8  # share of an orbital that the electrons of the other spin occupy: below, it is (partly) unpaired
CORE_GAP = 0.3        # Ha between the core and the valence orbitals
# Core orbitals of an atom up to this atomic number: the filled shells below the valence shell.
CORE_ORBITALS = ((2, 0), (10, 1), (18, 5), (30, 9), (36, 14), (48, 18), (54, 23), (71, 27), (80, 34), (86, 39))


def _host(array):
    """A NumPy array from a NumPy or CuPy one."""
    return np.asarray(array.get() if hasattr(array, "get") else array, dtype=float)


class _Tee(io.StringIO):
    """Keeps what is printed while passing it on."""

    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def write(self, text):
        self.stream.write(text)
        return super().write(text)

    def flush(self):
        self.stream.flush()


# ---------------------------------------------------------------- atomic charges
def calculate_charges(result, method):
    """The charge of every atom (and its spin population after a spin-polarized SCF) with one method."""
    from pyfock import Charges
    mol, basis = result["mol"], result["basis"]
    spins = result.get("dmat_spins")
    dmat = result["dmat"] if spins is None else tuple(spins)
    options = {} if method == "mulliken" else {"ncores": int(result["settings"]["ncores"])}
    values = getattr(Charges, method)(mol, basis, dmat, **options)
    charges, populations = (values, None) if spins is None else values
    charges = np.asarray(charges, dtype=float)
    # Bader: the electrons around a maximum of the density between the atoms belong to no atom.
    missing = float(charges.sum()) - int(result["settings"].get("charge") or 0)
    return {"charges": charges.tolist(),
            "spin_populations": None if populations is None else np.asarray(populations, dtype=float).tolist(),
            "unassigned_electrons": missing if method == "bader" and missing > 0.05 else 0.0}


def computed(charges):
    """The methods that were computed, in the order of CHARGE_METHODS."""
    return [method for method in CHARGE_METHODS if method in (charges or {})]


def charges_table(charges, symbols):
    """Every computed charge (and spin population) as one table with a row per atom."""
    import pandas as pd
    table = pd.DataFrame({"Atom": [f"{symbol}{i + 1}" for i, symbol in enumerate(symbols)]})
    for method in computed(charges):
        table[f"{CHARGE_METHODS[method]} charge"] = charges[method]["charges"]
    for method in computed(charges):
        if charges[method].get("spin_populations") is not None:
            table[f"{CHARGE_METHODS[method]} spin population"] = charges[method]["spin_populations"]
    return table


def signed(value, digits=2):
    """A charge as text with a real minus sign, and without the sign of a rounded zero."""
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0.0 else text.replace("-", "−")


def extreme(values, names, sign):
    """The most negative (sign -1) or most positive (+1) atoms as text, with those that round to the same: "H2, H3 (+0.18 e)"."""
    values = np.asarray(values)
    best = sign * float((sign * values).max())
    same = [name for name, value in zip(names, values) if abs(value - best) < 0.005]
    shown = ", ".join(same) if len(same) <= 3 else f"{same[0]} and {len(same) - 1} other atoms"
    return f"**{shown}** ({signed(best)} e)"


# ---------------------------------------------------------------- names of localized orbitals
def scheme_key(scheme, cores=False):
    return f"{scheme}+cores" if cores else scheme


def split_key(key):
    """(scheme, whether the cores take part) of a key."""
    scheme, _, rest = key.partition("+")
    return scheme, rest == "cores"


def key_name(key):
    scheme, cores = split_key(key)
    return SCHEMES.get(scheme, scheme) + (" with cores" if cores else "")


def orbital_id(key, spin, number):
    return ":".join([PREFIX, key] + ([] if spin is None else [spin]) + [str(int(number))])


def is_localized(orbital):
    return isinstance(orbital, str) and orbital.startswith(PREFIX + ":")


def split_id(orbital):
    """(key, spin, number) of a localized orbital's name."""
    parts = orbital.split(":")
    return parts[1], parts[2] if len(parts) == 4 else None, int(parts[-1])


def orbital_title(orbital):
    key, spin, number = split_id(orbital)
    return f"{key_name(key)} {'' if spin is None else open_shell.SYMBOLS[spin] + ' '}{number}"


def file_stem(key):
    """The name of a scheme's files: "boys", "boys_with_cores"."""
    return key.replace("+", "_with_")


def cube_stem(orbital):
    key, spin, number = split_id(orbital)
    return "_".join(["LMO", file_stem(key)] + ([] if spin is None else [spin]) + [str(number)])


def script_variable(key, spin=None):
    """The variable that holds the localized orbitals in an input script."""
    return "_".join(["localized", file_stem(key)] + ([] if spin is None else [spin]))


def labels(localized):
    """{name of a localized orbital: what it is}, for the menus."""
    return {orbital_id(key, orbital["spin"], orbital["number"]): orbital["label"]
            for key, entry in (localized or {}).items() for orbital in entry["orbitals"]}


# ---------------------------------------------------------------- localized orbitals
def inner_shells(mol):
    """The number of core orbitals of every atom, without those that an effective core potential replaces."""
    found = []
    for number, charge in zip(mol.element_numbers(), mol.Zcharges):
        shells = next((core for last, core in CORE_ORBITALS if number <= last), CORE_ORBITALS[-1][1])
        found.append(max(0, shells - int(round(number - charge)) // 2))
    return found


def core_count(mol, energies):
    """How many of the lowest orbitals are left out as cores: at most the inner shells of the atoms, and only where a gap
    separates them from the orbitals above (the 2p shell of sodium lies next to the 2s shell of fluorine)."""
    count = sum(inner_shells(mol))
    for ncore in range(min(count, len(energies) - 1), 0, -1):
        if energies[ncore] - energies[ncore - 1] >= CORE_GAP:
            return ncore
    return 0


def _ranges(mol, dft, cores):
    """[(spin, first, last)]: the columns of the occupied orbitals to localize, for every spin that has any."""
    occupied = [(spin, energies, int(np.count_nonzero(occupations > 1e-8)))
                for spin, energies, occupations in open_shell.channels(dft)]
    found = []
    if not cores:
        found = [(spin, core_count(mol, energies), last) for spin, energies, last in occupied if last]
        found = [(spin, first, last) for spin, first, last in found if first < last]
    # An ion such as Li+ has nothing but cores.
    return found or [(spin, 0, last) for spin, _, last in occupied if last]


def _coefficients(dft, spin):
    coefficients = getattr(dft, "mo_coefficients" if spin is None else f"mo_coefficients_{spin}", None)
    if coefficients is None:
        raise ValueError("the orbitals of this calculation were not saved")
    return _host(coefficients)


def _axis_character(basis, orbital, start, end):
    """σ, π or δ for a bond with one angular momentum about its axis, "bent" for a mixture.

    The orbital is sampled on rings around the axis (Bohr) and divided into parts that change as cos(m φ)."""
    from pyfock.Integrals.bf_val_helpers import eval_bfs
    axis = (end - start) / np.linalg.norm(end - start)
    side = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    angles = 2.0 * np.pi * np.arange(12) / 12
    around = np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * other
    radii, along = np.array([1.0, 2.0, 3.0]), np.array([0.3, 0.4, 0.5, 0.6, 0.7])
    points = (start + along[:, None, None, None] * (end - start) + radii[None, :, None, None] * around[None, None]).reshape(-1, 3)
    values = (eval_bfs(basis, np.ascontiguousarray(points)) @ orbital).reshape(len(along), len(radii), len(angles))
    waves = np.abs(np.fft.rfft(values, axis=2)) ** 2
    waves[:, :, 1:-1] *= 2.0
    parts = np.einsum("alm,l->m", waves, radii)
    share = parts / max(parts.sum(), 1e-300)
    return next((name for m, name in enumerate("σπδ") if share[m] >= PURE), "bent")


def _describe(atoms, names, core, partner, character):
    """(type, label) of an orbital from the atoms that carry it, the largest share first, and the share of it that the
    electrons of the other spin occupy as well (1 for a closed shell)."""
    where = [names[a] for a, share in atoms if share >= SHARE] or [names[atoms[0][0]]]
    if core:
        return "core", f"Core of {where[0]}"
    if partner < UNPAIRED:
        return "unpaired electron", f"Unpaired electron on {', '.join(where)}"
    partly = ", partly unpaired" if partner < PARTLY else ""
    if len(where) == 1:
        return "lone pair", f"Lone pair on {where[0]}{partly}"
    if character is not None:
        pair = "–".join(names[a] for a in sorted(a for a, _ in atoms[:2]))
        return "bond", f"{pair} {character} bond{partly}"
    return "delocalized", f"Delocalized over {', '.join(where)}{partly}"


def localize(result, scheme, cores=False):
    """Rotate the occupied orbitals into bonds and lone pairs, and say what every one of them is."""
    from ase.data import chemical_symbols
    from pyfock import Localization
    mol, basis, dft = result["mol"], result["basis"], result["dft"]
    ncores = int(result["settings"]["ncores"])
    ranges = _ranges(mol, dft, cores)
    if not ranges:
        raise ValueError("there are no occupied orbitals")
    names = [f"{chemical_symbols[number]}{i + 1}" for i, number in enumerate(mol.element_numbers())]
    positions = np.asarray(mol.coordsBohrs, dtype=float)
    to_angstrom = 0.529177210903
    printed = _Tee(sys.stdout)
    localized, systems = {}, {}
    for spin, first, last in ranges:
        if spin is not None:
            print(f"\n{spin.capitalize()} electrons, orbitals {first} to {last - 1}:")
        with contextlib.redirect_stdout(printed):
            localized[spin] = _host(getattr(Localization, scheme)(mol, basis, _coefficients(dft, spin)[:, first:last], ncores=ncores))
        systems[spin] = Localization._System(mol, basis, localized[spin], ncores)

    orbitals = []
    for spin, first, last in ranges:
        system, C = systems[spin], localized[spin]
        with system.threads():
            centres, spreads = system.centres_and_spreads(C)
            left, right, owner = system.population_factors(C)
            Cc = system.cartesian(C)
            overlap = system.moments[0] @ Cc
            partner = np.ones(C.shape[1])
            if spin is not None:
                rival = "beta" if spin == "alpha" else "alpha"
                occupied = next(int(np.count_nonzero(o > 1e-8)) for s, _, o in open_shell.channels(dft) if s == rival)
                partner = np.sum((system.cartesian(_coefficients(dft, rival)[:, :occupied]).T @ overlap) ** 2, axis=0)
            shares = np.zeros((mol.natoms, C.shape[1]))
            np.add.at(shares, owner, left * right)
            # The cores are the most compact orbitals of an atom, as many as its inner shells that were not left out
            canonical = system.cartesian(_coefficients(dft, spin)[:, :first])
            left_out = np.zeros(mol.natoms)
            np.add.at(left_out, np.asarray(basis.bfs_atoms, dtype=int), np.sum(canonical * (system.moments[0] @ canonical), axis=1))
            inner = np.asarray(inner_shells(mol)) - np.round(left_out).astype(int)
            in_core = set()
            for atom in range(mol.natoms):
                own = [i for i in np.argsort(spreads, kind="stable") if shares[atom, i] > 0.95]
                in_core.update(own[:max(inner[atom], 0)])
            for i in range(C.shape[1]):
                order = np.argsort(-np.round(shares[:, i], 3), kind="stable")
                atoms = [(int(a), float(shares[a, i])) for a in order[:6] if shares[a, i] >= 0.05] or [(int(order[0]), float(shares[order[0], i]))]
                carrying = [a for a, share in atoms if share >= SHARE]
                character = None
                if len(carrying) == 2 and i not in in_core:
                    character = _axis_character(basis, Cc[:, i], positions[carrying[0]], positions[carrying[1]])
                kind, label = _describe(atoms, names, i in in_core, partner[i], character)
                orbitals.append({
                    "number": i + 1, "spin": spin, "type": kind, "character": character if kind == "bond" else None, "label": label,
                    "atoms": [[a, round(share, 4)] for a, share in atoms],
                    "centre_angstrom": [round(float(x), 5) for x in centres[i] * to_angstrom], "spread_bohr2": float(spreads[i]),
                })
    return {"scheme": scheme, "cores": bool(cores), "converged": "has not converged" not in printed.getvalue(),
            "ranges": [[spin, int(first), int(last)] for spin, first, last in ranges], "orbitals": orbitals,
            "coefficients": localized}


def orbital_coefficients(localized, orbital):
    """The coefficients of one localized orbital, in the basis functions of the SCF's orbitals."""
    key, spin, number = split_id(orbital)
    if key not in (localized or {}):
        raise ValueError(f"the {key_name(key)} orbitals have not been computed")
    return localized[key]["coefficients"][spin][:, number - 1]


def record(localized):
    """The localized orbitals without their coefficients, as plain JSON."""
    return {key: {name: value for name, value in entry.items() if name != "coefficients"} for key, entry in (localized or {}).items()}


def save_coefficients(path, entry):
    """Write the coefficients of a scheme's orbitals to an .npz file, one array per spin."""
    np.savez_compressed(path, **{spin or "orbitals": array for spin, array in entry["coefficients"].items()})


def load_coefficients(path):
    with np.load(path) as arrays:
        return {None if name == "orbitals" else name: arrays[name] for name in arrays.files}


def ordered(entry):
    """The orbitals for a table: bonds first, then lone pairs, and the cores last."""
    return sorted(entry["orbitals"], key=lambda o: (TYPES.index(o["type"]), o["spin"] or "", o["number"]))


def atoms_text(orbital, symbols):
    """Which atoms carry an orbital: "O1 57 %, H2 44 %" (a Mulliken share can exceed 100 % a little, which only confuses)."""
    return ", ".join(f"{symbols[a]}{a + 1} {100 * min(share, 1.0):.0f} %" for a, share in orbital["atoms"])


def orbitals_table(entry, symbols):
    """The localized orbitals as a table (for the page and the CSV file)."""
    import pandas as pd
    rows = []
    for orbital in ordered(entry):
        x, y, z = orbital["centre_angstrom"]
        row = {"Orbital": orbital["number"], "What it is": orbital["label"], "On atoms": atoms_text(orbital, symbols),
               "Spread (Bohr²)": orbital["spread_bohr2"], "Centre x (Å)": x, "Centre y (Å)": y, "Centre z (Å)": z}
        if orbital["spin"] is not None:
            row = {"Orbital": row.pop("Orbital"), "Spin": open_shell.SYMBOLS[orbital["spin"]], **row}
        rows.append(row)
    return pd.DataFrame(rows)


def counts(entry):
    """{type: how many orbitals are of it}, in the order of TYPES, without those that do not occur. For a spin-polarized
    calculation, a text with the number of each spin: "3 α · 3 β"."""
    found = {}
    for kind in TYPES:
        spins = [orbital["spin"] for orbital in entry["orbitals"] if orbital["type"] == kind]
        if spins:
            found[kind] = str(len(spins)) if spins[0] is None else " · ".join(
                f"{spins.count(spin)} {symbol}" for spin, symbol in open_shell.SYMBOLS.items() if spin in spins)
    return found


def scheme_for(scheme, natoms):
    """The scheme to use: Pipek-Mezey cannot decide anything for a single atom, where Boys can."""
    return "boys" if natoms == 1 and scheme == "pipek_mezey" else scheme


def scheme_note(scheme, cores, numbers):
    """What to know about this choice for this molecule, or None."""
    if scheme != "pipek_mezey":
        return None
    if len(numbers) == 1:
        return "Pipek–Mezey looks at how charge is divided between atoms, so it cannot decide anything for a single atom: Boys is used."
    if len(numbers) == 2 and numbers[0] == numbers[1]:
        return ("Between two equal atoms every bond is shared evenly, so Pipek–Mezey cannot tell σ from π bonds here and may mix them. "
                "Boys gives a definite answer.")
    if cores:
        return "Pipek–Mezey can mix the cores of an atom with its lone pairs. Leave the cores out, or use Boys."
    return None


def centre_labels(entry, distance=0.15):
    """[(position in Å, "4, 5")]: the numbers of the orbitals at their centres; close ones share a label."""
    groups = []
    for orbital in entry["orbitals"]:
        if orbital["type"] == "core" or orbital["spin"] == "beta":
            continue  # the cores sit on the nuclei, and most beta orbitals on top of the alpha ones
        centre = np.asarray(orbital["centre_angstrom"], dtype=float)
        group = next((g for g in groups if np.linalg.norm(g[0] - centre) < distance), None)
        if group is None:
            groups.append((centre, [orbital["number"]]))
        else:
            group[1].append(orbital["number"])
    return [(centre, ", ".join(str(number) for number in numbers)) for centre, numbers in groups]


# ---------------------------------------------------------------- what was done, in a few words
def calculating(task):
    """What a charge or localization task is doing, for the page and the log."""
    if task["kind"] == "charges":
        return f"Calculating {CHARGE_METHODS[task['method']]} charges"
    return f"Localizing the orbitals ({key_name(scheme_key(task['scheme'], task.get('cores')))})"


def localize_action(entry):
    """What build_input_script needs to repeat this localization."""
    return {"kind": "localize", "scheme": entry["scheme"], "cores": entry["cores"], "ranges": entry["ranges"]}


def summary(charges, localized):
    """For the list of runs: "Charges: Mulliken, Bader · Orbitals: Boys"."""
    parts = []
    if computed(charges):
        parts.append("Charges: " + ", ".join(CHARGE_METHODS[method] for method in computed(charges)))
    if localized:
        parts.append("Orbitals: " + ", ".join(key_name(key) for key in localized))
    return " · ".join(parts)


def script_lines(action, polarized):
    """The part of an input script that repeats a charge calculation or a localization."""
    if action["kind"] == "charges":
        method = action["method"]
        cores = "" if method == "mulliken" else ", ncores=ncores"
        if polarized:
            call = f"{method}_charges, {method}_spin_populations = Charges.{method}(mol, basis, (dmat_alpha, dmat_beta){cores})"
        else:
            call = f"{method}_charges = Charges.{method}(mol, basis, dmat{cores})"
        return f"\n# {CHARGE_METHODS[method]} charges of the atoms from the converged density\n{call}\n"
    scheme, key = action["scheme"], scheme_key(action["scheme"], action["cores"])
    lines = [f"\n# Localized orbitals ({SCHEMES[scheme].replace('–', '-')}): the occupied orbitals turned into bonds and lone pairs"
             + ("" if action["cores"] else ", without the cores")]
    for spin, first, last in action["ranges"]:
        orbitals = f"dft.mo_coefficients{'' if spin is None else '_' + spin}[:, {first}:{last}]"
        lines.append(f"{script_variable(key, spin)} = Localization.{scheme}(mol, basis, {orbitals}, ncores=ncores)")
    return "\n".join(lines) + "\n"
