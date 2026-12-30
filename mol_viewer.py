"""A small, self-contained 3D molecule viewer for the PyFock GUI.

Plain WebGL and JavaScript in one static file (mol_viewer_frontend/index.html): no JavaScript
libraries, nothing fetched from the internet, so it works the same on the hosted app and on a
local `streamlit run` (Windows, macOS, Linux), offline included. Python needs only numpy and
ASE, which the GUI already uses. The background is transparent and labels follow the app's
light or dark theme. Browsers without WebGL get a simple 2D drawing instead.

One scene holds the structure, any number of vector layers (forces, dipole, ...), any number of
volumetric surfaces (orbitals, density) from cube files and, optionally, trajectory frames (a
geometry optimization) to step through or play. With toolbar=True the viewer shows its own
controls: display style, atom labels, layer toggles, a surface picker with live isovalue and
opacity sliders, frame controls, spin, reset, PNG and XYZ export, and clicking atoms selects
them and measures distances, angles and dihedrals. All of this acts in the browser, without a
Streamlit rerun; the view is remembered across reruns for the same structure.

Two ways to put a viewer on a page:
    show(scene_html(atoms, ...), height=480)        # embedded HTML, display only
    edit = scene(atoms, ..., editable=True, key=k)   # a component: atoms can also be deleted or
                                                     # replaced, and the edit comes back as a value
"""
import base64
import functools
import hashlib
import json
from io import StringIO
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components
from ase import Atoms
from ase.data import chemical_symbols, covalent_radii, vdw_radii
from ase.data.colors import jmol_colors

FRONTEND_DIR = Path(__file__).resolve().parent / "mol_viewer_frontend"
PAYLOAD_MARKER = "/*__PAYLOAD__*/null"
BOHR_TO_ANGSTROM = 0.529177210903
EDITABLE_ELEMENTS = range(1, 55)  # H to Xe: what the basis sets offered by the GUI cover
ARROW_COLOR = "#e45756"
POSITIVE_LOBE_COLOR = "#e45756"
NEGATIVE_LOBE_COLOR = "#4c78a8"
SPIN_DENSITY_ISO = 0.01  # a spin density is much smaller than an orbital or the density


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(round(255 * min(max(c, 0.0), 1.0))) for c in rgb)


def _bonds(numbers, positions):
    """Pairs closer than the sum of covalent radii plus 0.4 Å."""
    radii = covalent_radii[numbers]
    pairs = []
    for start in range(0, len(numbers), 512):  # in blocks, so large structures stay cheap
        block = positions[start:start + 512]
        distances = np.linalg.norm(block[:, None, :] - positions[None, :, :], axis=-1)
        cutoff = radii[start:start + 512, None] + radii[None, :] + 0.4
        i, j = np.nonzero((distances < cutoff) & (distances > 0.1))
        i = i + start
        keep = i < j
        pairs.extend(zip(i[keep].tolist(), j[keep].tolist()))
    return pairs


def _initial_rotation(positions):
    """Rotation that puts the molecule's longest extent across the screen and its flattest
    direction toward the viewer (planar molecules appear face-on)."""
    if len(positions) < 2:
        return np.eye(3)
    centred = positions - positions.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    rotation = vectors[:, ::-1].T.copy()
    if np.linalg.det(rotation) < 0:
        rotation[2] *= -1
    return rotation


def _tilt(about_x_degrees, about_y_degrees):
    a, b = np.radians(about_x_degrees), np.radians(about_y_degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return ry @ rx


def _atom_payload(numbers, positions):
    numbers = np.asarray(numbers, dtype=int)
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    vdw = vdw_radii[numbers]
    vdw = np.where(np.isfinite(vdw), vdw, np.maximum(1.6 * covalent_radii[numbers], 1.2))
    return {
        "pos": np.round(positions, 5).ravel().tolist(),
        "color": [_hex(jmol_colors[z]) for z in numbers],
        "vdw": np.round(vdw, 3).tolist(),
        "cov": np.round(covalent_radii[numbers], 3).tolist(),
        "sym": [chemical_symbols[z] for z in numbers],
        "bonds": _bonds(numbers, positions),
    }, _initial_rotation(positions)


@functools.lru_cache(maxsize=1)
def _element_table():
    """Colour, van der Waals and covalent radius of the elements the editor can place."""
    table = {}
    for z in EDITABLE_ELEMENTS:
        vdw = vdw_radii[z] if np.isfinite(vdw_radii[z]) else max(1.6 * covalent_radii[z], 1.2)
        table[chemical_symbols[z]] = [_hex(jmol_colors[z]), round(float(vdw), 3), round(float(covalent_radii[z]), 3)]
    return table


def _vector_list(vector):
    return [round(float(value), 5) for value in np.asarray(vector, dtype=float).ravel()[:3]]


def _vectors_payload(part):
    return {
        "arrows": [
            {"start": _vector_list(a["start"]), "end": _vector_list(a["end"]),
             "radius": float(a.get("radius", 0.07)), "color": a.get("color", ARROW_COLOR)}
            for a in part.get("arrows", ())
        ],
        "labels": [
            {"pos": _vector_list(label["pos"]), "text": str(label["text"]),
             "color": label.get("color", ARROW_COLOR), "size": int(label.get("size", 15)),
             **({"chip": True} if label.get("chip") else {}),
             **({} if label.get("atom") is None else {"atom": int(label["atom"])})}
            for label in part.get("labels", ())
        ],
    }


def _layer_payload(layer):
    payload = {
        "id": str(layer.get("id", layer.get("label", "layer"))),
        "label": str(layer.get("label", layer.get("id", "Layer"))),
        "visible": bool(layer.get("visible", True)),
        **({"group": str(layer["group"])} if layer.get("group") else {}),
        **_vectors_payload(layer),
    }
    if layer.get("frames") is not None:  # one set of arrows and labels per trajectory frame
        payload["frames"] = [_vectors_payload(part or {}) for part in layer["frames"]]
    return payload


def _parse_cube(cube_text):
    lines = cube_text.splitlines()
    header = lines[2].split()
    natoms = int(header[0])
    origin = np.array(header[1:4], dtype=float)
    dims, axes = [], []
    for row in lines[3:6]:
        parts = row.split()
        dims.append(abs(int(parts[0])))
        axes.append(np.array(parts[1:4], dtype=float))
    # A positive point count means Bohr, a negative one means Å (Gaussian cube convention).
    to_angstrom = BOHR_TO_ANGSTROM if int(lines[3].split()[0]) > 0 else 1.0
    numbers, positions = [], []
    for row in lines[6:6 + abs(natoms)]:
        parts = row.split()
        numbers.append(int(float(parts[0])))
        positions.append([float(x) for x in parts[2:5]])
    first_value_line = 6 + abs(natoms) + (1 if natoms < 0 else 0)
    values = np.array(" ".join(lines[first_value_line:]).split(), dtype=np.float32)
    count = dims[0] * dims[1] * dims[2]
    if values.size < count:
        raise ValueError("cube file has fewer values than its grid")
    return {
        "numbers": np.array(numbers, dtype=int),
        "positions": np.array(positions, dtype=float) * to_angstrom,
        "origin": origin * to_angstrom,
        "axes": np.array(axes) * to_angstrom,
        "dims": dims,
        "values": values[:count],
    }


@functools.lru_cache(maxsize=48)
def _grid_data(cube_text):
    """Grid geometry (Å) and values (base64 float32) of a cube file; cached because a page
    rerun rebuilds the same viewer."""
    cube = _parse_cube(cube_text)
    return {
        "dims": cube["dims"],
        "origin": _vector_list(cube["origin"]),
        "axes": [_vector_list(axis) for axis in cube["axes"]],
        "data": base64.b64encode(cube["values"].astype("<f4").tobytes()).decode("ascii"),
    }


def _structure_key(atoms):
    digest = hashlib.sha1(np.asarray(atoms.get_atomic_numbers(), dtype=np.int64).tobytes())
    digest.update(np.round(np.asarray(atoms.get_positions(), dtype=float), 4).tobytes())
    return digest.hexdigest()[:16]


def scene_payload(atoms, style="ball-stick", layers=(), surfaces=(), isovalue=0.05, opacity=0.9,
                  active_surface=-1, toolbar=False, key=None, focus=None, name="pyfock-view",
                  atom_labels=False, frames=None, frame=None, home_frame=None, editable=False, atom_colors=None):
    """Everything the viewer draws, as a JSON-ready dict.

    atoms:    an ASE Atoms object; with frames, the structure of the home frame.
    layers:   dicts with id, label, arrows (dicts: start, end in Å; radius, color), labels
              (dicts: pos in Å, text; color, size in px; chip=True for white text on a patch of
              the color; atom, the index of the atom it belongs to, to leave it out while another
              atom covers that one) and visible. Only one layer of a group is shown at a time.
              With frames, a layer may instead give "frames": one {arrows, labels} per frame.
    surfaces: dicts with name, cube_text and signed (True draws the -isovalue lobe too). They
              belong to the home frame and are shown only there. They share one isovalue, except
              those with an isovalue of their own (a spin density), which share another one.
    active_surface: index of the surface shown first (-1 for none).
    frames:   trajectory frames, dicts with positions ((n, 3) Å, same atoms as `atoms`) and an
              optional label; frame is the one shown first, home_frame the one `atoms`, the
              static layers and the surfaces belong to (both default to the last frame).
    key:      remembers the view across reruns (defaults to a hash of the structure when the
              toolbar is shown); focus: a new value makes the viewer switch to active_surface
              even if a different surface was remembered.
    editable: offer deleting and replacing atoms (only `scene` can return the edit).
    atom_colors: optional "#rrggbb" per atom instead of the element colours.
    """
    atom_data, rotation = _atom_payload(atoms.get_atomic_numbers(), atoms.get_positions())
    if atom_colors is not None:
        atom_data["color"] = [str(color) for color in atom_colors]
    surfaces = list(surfaces)
    active = int(active_surface) if surfaces and active_surface is not None and active_surface >= 0 else -1
    if active >= 0:
        # Start tilted: face-on, a lobe in front of the molecular plane would hide the one behind it.
        rotation = _tilt(40, 20) @ rotation
    if key is None and toolbar:
        key = _structure_key(atoms)
    grids = []
    for surface in surfaces:
        grid = dict(_grid_data(surface["cube_text"]))
        grid["name"] = str(surface.get("name", f"Surface {len(grids) + 1}"))
        grid["signed"] = bool(surface.get("signed", True))
        if surface.get("isovalue"):
            grid["iso"] = abs(float(surface["isovalue"]))
        grids.append(grid)
    payload = {
        "style": style,
        "atoms": atom_data,
        "rotation": rotation.ravel().tolist(),
        "layers": [_layer_payload(layer) for layer in layers],
        "grids": grids,
        "active": active,
        "iso": abs(float(isovalue)),
        "opacity": float(opacity),
        "colors": {"pos": POSITIVE_LOBE_COLOR, "neg": NEGATIVE_LOBE_COLOR},
        "toolbar": bool(toolbar),
        "key": key,
        "focus": None if focus is None else str(focus),
        "name": str(name),
        "atomLabels": bool(atom_labels),
        "editable": bool(editable),
    }
    if frames is not None and len(frames) > 1:
        numbers = atoms.get_atomic_numbers()
        count = len(frames)
        payload["frames"] = []
        for item in frames:
            positions = np.asarray(item["positions"], dtype=float).reshape(-1, 3)
            if len(positions) != len(numbers):
                raise ValueError("every trajectory frame needs the same atoms as the structure")
            payload["frames"].append({"pos": np.round(positions, 5).ravel().tolist(), "bonds": _bonds(numbers, positions),
                                      "label": str(item.get("label", ""))})
        payload["home"] = count - 1 if home_frame is None else int(home_frame) % count
        payload["frame"] = payload["home"] if frame is None else int(frame) % count
    if editable:
        payload["elements"] = _element_table()
    return payload


def scene_html(atoms, **options):
    """A standalone viewer page (for show()); the options are those of scene_payload."""
    options.pop("editable", None)  # an embedded page cannot hand an edit back
    return _page(scene_payload(atoms, **options))


_COMPONENT = None


def _component():
    global _COMPONENT
    if _COMPONENT is None:  # declared on first use: declaring needs a running Streamlit app
        _COMPONENT = components.declare_component("pyfock_viewer", path=str(FRONTEND_DIR))
    return _COMPONENT


def scene(atoms, height=480, key="pyfock_viewer", on_change=None, args=None, **options):
    """Put an interactive viewer on the page as a Streamlit component and return its value.

    The options are those of scene_payload (toolbar defaults to True). With editable=True the
    value, after the user deleted or replaced atoms, is a dict {"id", "kind": "edit", "xyz",
    "summary"}; it stays the same until the next edit, so compare ids to act on each edit once.
    The value is also in st.session_state[key], and on_change runs before the next rerun.
    """
    options.setdefault("toolbar", True)
    payload = json.dumps(scene_payload(atoms, **options), separators=(",", ":"))
    return _component()(payload=payload, height=int(height), key=key, default=None,
                        on_change=on_change, args=args)


def atoms_html(atoms, style="ball-stick", arrows=(), labels=()):
    """Viewer for an ASE Atoms object.

    arrows: dicts with start, end (Å), and optional radius, color.
    labels: dicts with pos (Å), text, and optional color, size (px).
    """
    layers = [{"id": "vectors", "label": "Vectors", "arrows": arrows, "labels": labels}] if (arrows or labels) else []
    return scene_html(atoms, style=style, layers=layers)


def xyz_html(xyz_text, style="ball-stick"):
    from ase.io import read
    return atoms_html(read(StringIO(xyz_text.strip() + "\n"), format="xyz"), style=style)


def cube_html(cube_text, isovalue, opacity=0.9, signed=True, style="ball-stick"):
    """Viewer for a Gaussian cube file with isosurfaces at +isovalue (and -isovalue if signed)."""
    cube = _parse_cube(cube_text)
    atoms = Atoms(numbers=cube["numbers"], positions=cube["positions"])
    return scene_html(atoms, style=style, surfaces=[{"name": "Surface", "cube_text": cube_text, "signed": signed}],
                      isovalue=isovalue, opacity=opacity, active_surface=0)


def show(html, height=420, width=None):
    """Put a viewer on the page (the one place that embeds HTML, should Streamlit's API change)."""
    if width is None:
        components.html(html, height=height)
    else:
        components.html(html, height=height, width=width)


@functools.lru_cache(maxsize=1)
def _template():
    return (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")


def _page(payload):
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    template = _template()
    if PAYLOAD_MARKER not in template:
        raise RuntimeError("mol_viewer_frontend/index.html lost its payload marker")
    return template.replace(PAYLOAD_MARKER, data, 1)
