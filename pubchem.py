"""Import a molecule from PubChem by name, CID or SMILES.

PubChem's computed 3D conformer is used when there is one. Otherwise (salts, metal complexes,
very large or very flexible molecules) the 2D drawing is turned into a rough starting structure:
bond lengths are scaled to covalent radii, hydrogens are put at their bond distance, and the
atoms are nudged slightly out of the plane so that a geometry optimization can make it 3D.

Only the Python standard library is used for the web requests (PUG REST, no API key).
"""
import json
import random
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

import deployment
from ase.data import atomic_numbers, covalent_radii

PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
TIMEOUT = 20
HEADERS = {"User-Agent": "PyFock-GUI/1.0 (molecule import; https://github.com/manassharma07/PyFock-GUI)"}


class PubChemError(Exception):
    """A message for the user: nothing found, PubChem unreachable, or an unusable record."""


def _get(path, data=None):
    """Text of a PUG REST answer, or None when PubChem has no such record."""
    request = urllib.request.Request(PUG + path, data=data, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            return None
        if exc.code == 503:
            raise PubChemError("PubChem is busy right now. Please try again in a few seconds.") from exc
        raise PubChemError(f"PubChem answered with an error (HTTP {exc.code}).") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PubChemError("Could not reach PubChem. Check the internet connection and try again.") from exc


def find_cid(query, smiles=False):
    """The PubChem compound ID for a name or CID, or (smiles=True) for a SMILES string.

    The two are kept apart on purpose: "CO" is carbon monoxide as a name but methanol as SMILES.
    """
    query = (query or "").strip()
    if not query:
        raise PubChemError("Enter a SMILES string." if smiles else "Enter a compound name or a PubChem CID.")
    if smiles:
        text = _get("/compound/smiles/cids/TXT", data=urllib.parse.urlencode({"smiles": query}).encode())
    elif query.isdigit():
        return int(query)
    else:
        text = _get("/compound/name/" + urllib.parse.quote(query, safe="") + "/cids/TXT")
    cids = [int(word) for word in (text or "").split() if word.isdigit() and int(word) > 0]
    if not cids:
        what = "this SMILES string" if smiles else f"“{query}”"
        raise PubChemError(f"PubChem found no compound for {what}. Check the spelling or try a CID or SMILES string.")
    return cids[0]


def parse_sdf(sdf):
    """Symbols, positions (n, 3), bonds [(i, j)] and net charge of the first molecule of an SDF (V2000)."""
    lines = sdf.splitlines()
    if len(lines) < 4 or "V2000" not in lines[3]:
        raise PubChemError("PubChem returned a structure in a format this importer does not read.")
    natoms, nbonds = int(lines[3][0:3]), int(lines[3][3:6])
    try:
        deployment.check_size(natoms, "pubchem_atoms", "atoms")
    except ValueError as exc:
        raise PubChemError(str(exc)) from None
    symbols, positions, bonds, charge = [], [], [], 0
    for line in lines[4:4 + natoms]:
        parts = line.split()
        positions.append([float(parts[0]), float(parts[1]), float(parts[2])])
        symbols.append(parts[3].capitalize())
    for line in lines[4 + natoms:4 + natoms + nbonds]:
        bonds.append((int(line[0:3]) - 1, int(line[3:6]) - 1))
    for line in lines[4 + natoms + nbonds:]:
        if line.startswith("M  CHG"):
            parts = line.split()[3:]
            charge += sum(int(parts[k + 1]) for k in range(0, len(parts) - 1, 2))
        if line.startswith("M  END"):
            break
    unknown = sorted({s for s in symbols if s not in atomic_numbers})
    if unknown:
        raise PubChemError("The record contains atoms the GUI cannot use: " + ", ".join(unknown) + ".")
    return symbols, np.array(positions, dtype=float), bonds, charge


def lift_2d(symbols, positions, bonds, seed=0):
    """A rough 3D starting structure from a 2D drawing (see the module docstring)."""
    positions = np.array(positions, dtype=float)
    radii = covalent_radii[[atomic_numbers[s] for s in symbols]]
    heavy = [(i, j) for i, j in bonds if symbols[i] != "H" and symbols[j] != "H"] or list(bonds)
    ratios = [(radii[i] + radii[j]) / np.linalg.norm(positions[i] - positions[j])
              for i, j in heavy if np.linalg.norm(positions[i] - positions[j]) > 1e-6]
    positions *= float(np.median(ratios)) if ratios else 1.5
    for i, j in bonds:  # hydrogens at their bond length from the atom they are bound to
        if symbols[j] == "H" and symbols[i] != "H":
            i, j = j, i
        if symbols[i] == "H" and symbols[j] != "H":
            direction = positions[i] - positions[j]
            norm = np.linalg.norm(direction)
            if norm > 1e-6:
                positions[i] = positions[j] + direction / norm * (radii[i] + radii[j])
    rng = random.Random(seed)
    for row in positions:  # break the plane, or forces would keep the molecule flat
        row[2] += rng.uniform(-0.12, 0.12)
    return positions


def to_xyz(symbols, positions, comment):
    lines = [str(len(symbols)), comment.replace("\n", " ")]
    lines += [f"{s:<2s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, (x, y, z) in zip(symbols, positions)]
    return "\n".join(lines) + "\n"


def fetch(query, smiles=False):
    """Look the compound up (by name or CID, or by SMILES) and return its structure.

    Returns a dict with cid, title, formula, dimension ("3D" or "2D"), charge (net, from the
    record), natoms and xyz (text with a comment line naming the source).
    """
    cid = find_cid(query, smiles=smiles)
    sdf, dimension = _get(f"/compound/cid/{cid}/SDF?record_type=3d"), "3D"
    if not sdf:
        sdf, dimension = _get(f"/compound/cid/{cid}/SDF?record_type=2d"), "2D"
    if not sdf:
        raise PubChemError(f"PubChem has no structure for CID {cid}.")
    symbols, positions, bonds, charge = parse_sdf(sdf)
    if dimension == "2D":
        positions = lift_2d(symbols, positions, bonds, seed=cid)
    title, formula = f"CID {cid}", ""
    properties = _get(f"/compound/cid/{cid}/property/Title,MolecularFormula/JSON")
    if properties:
        try:
            record = json.loads(properties)["PropertyTable"]["Properties"][0]
            title, formula = record.get("Title") or title, record.get("MolecularFormula", "")
        except (KeyError, IndexError, ValueError):
            pass
    comment = f"{title} (PubChem CID {cid}, {dimension} {'conformer' if dimension == '3D' else 'drawing, lifted to 3D'})"
    return {"cid": cid, "title": title, "formula": formula, "dimension": dimension, "charge": int(charge),
            "natoms": len(symbols), "xyz": to_xyz(symbols, positions, comment)}
