"""A small, self-contained 3D molecule viewer for the PyFock GUI.

Plain WebGL and JavaScript inlined into the page: no JavaScript libraries, nothing fetched
from the internet, so it works the same on the hosted app and on a local
`streamlit run` (Windows, macOS, Linux), offline included. Python needs only numpy and ASE,
which the GUI already uses. The background is transparent and labels follow the app's
light or dark theme, so the viewer blends into either. Browsers without WebGL get a simple
2D drawing of the structure instead.

One scene can hold the structure, any number of vector layers (forces, dipole, ...) and any
number of volumetric surfaces (orbitals, density) from cube files. With toolbar=True the
viewer shows its own controls: display style, atom labels, layer toggles, a surface picker
with live isovalue and opacity sliders, spin, reset and PNG export. All of these act in the
browser, without a Streamlit rerun; the view (rotation, zoom, toggles) is remembered across
reruns for the same structure.

Usage:
    show(atoms_html(atoms, style="ball-stick"), height=420)
    show(cube_html(cube_text, isovalue=0.05, opacity=0.9, signed=True), height=380)
    show(scene_html(atoms, layers=[...], surfaces=[...], toolbar=True), height=480)
"""
import base64
import functools
import hashlib
import json
from io import StringIO

import numpy as np
import streamlit.components.v1 as components
from ase import Atoms
from ase.data import chemical_symbols, covalent_radii, vdw_radii
from ase.data.colors import jmol_colors

BOHR_TO_ANGSTROM = 0.529177210903
ARROW_COLOR = "#e45756"
POSITIVE_LOBE_COLOR = "#e45756"
NEGATIVE_LOBE_COLOR = "#4c78a8"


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
        "sym": [chemical_symbols[z] for z in numbers],
        "bonds": _bonds(numbers, positions),
    }, _initial_rotation(positions)


def _vector_list(vector):
    return [round(float(value), 5) for value in np.asarray(vector, dtype=float).ravel()[:3]]


def _layer_payload(layer):
    return {
        "id": str(layer.get("id", layer.get("label", "layer"))),
        "label": str(layer.get("label", layer.get("id", "Layer"))),
        "visible": bool(layer.get("visible", True)),
        "arrows": [
            {"start": _vector_list(a["start"]), "end": _vector_list(a["end"]),
             "radius": float(a.get("radius", 0.07)), "color": a.get("color", ARROW_COLOR)}
            for a in layer.get("arrows", ())
        ],
        "labels": [
            {"pos": _vector_list(label["pos"]), "text": str(label["text"]),
             "color": label.get("color", ARROW_COLOR), "size": int(label.get("size", 15))}
            for label in layer.get("labels", ())
        ],
    }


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


@functools.lru_cache(maxsize=12)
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


def scene_html(atoms, style="ball-stick", layers=(), surfaces=(), isovalue=0.05, opacity=0.9,
               active_surface=-1, toolbar=False, key=None, focus=None, name="pyfock-view",
               atom_labels=False):
    """Viewer for an ASE Atoms object with optional vector layers and cube-file surfaces.

    layers:   dicts with id, label, arrows (dicts: start, end in Å; radius, color),
              labels (dicts: pos in Å, text; color, size in px) and visible.
    surfaces: dicts with name, cube_text and signed (True draws the -isovalue lobe too).
    active_surface: index of the surface shown first (-1 for none).
    key:      remembers the view across reruns (defaults to a hash of the structure when the
              toolbar is shown); focus: a new value makes the viewer switch to active_surface
              even if a different surface was remembered.
    """
    atom_data, rotation = _atom_payload(atoms.get_atomic_numbers(), atoms.get_positions())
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
    }
    return _page(payload)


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


def _page(payload):
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return _TEMPLATE.replace("__DATA__", data)


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  html, body { margin: 0; height: 100%; background: transparent; overflow: hidden;
               font-family: "Source Sans Pro", system-ui, -apple-system, "Segoe UI", sans-serif; }
  #wrap { position: relative; height: 100%; box-sizing: border-box; border-radius: 10px;
          border: 1px solid rgba(128, 128, 128, 0.28); overflow: hidden; cursor: grab;
          touch-action: none; user-select: none; -webkit-user-select: none;
          --fg: #fafafa; --chip: rgba(14, 17, 23, 0.72); --line: rgba(128, 128, 128, 0.38); --accent: #ff4b4b; }
  canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }
  #hint { position: absolute; left: 10px; right: 10px; bottom: 6px; font-size: 11px; opacity: 0.6;
          text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
          pointer-events: none; transition: opacity 0.3s; color: var(--fg); }
  #tb { position: absolute; left: 8px; top: 8px; right: 112px; display: flex; flex-wrap: wrap; gap: 6px;
        align-items: center; pointer-events: none; z-index: 2; }
  #tbr { position: absolute; right: 8px; top: 8px; display: flex; gap: 6px; z-index: 2; }
  #tbb { position: absolute; left: 8px; right: 8px; bottom: 8px; display: flex; flex-wrap: wrap; gap: 6px;
         align-items: center; pointer-events: none; z-index: 2; }
  #tb > *, #tbr > *, #tbb > * { pointer-events: auto; touch-action: auto; }
  .chip, .sel, .ic, .rng { box-sizing: border-box; height: 28px; border-radius: 999px; color: var(--fg);
        background: var(--chip); border: 1px solid var(--line); font: 500 12px/1 system-ui, -apple-system, "Segoe UI", sans-serif;
        -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px); }
  .chip { padding: 0 11px; cursor: pointer; }
  .chip.on { background: var(--accent); border-color: var(--accent); color: #fff; }
  .sel { padding: 0 26px 0 11px; cursor: pointer; appearance: none; -webkit-appearance: none; max-width: 170px;
         background-image: linear-gradient(45deg, transparent 50%, #888 50%), linear-gradient(135deg, #888 50%, transparent 50%);
         background-size: 5px 5px, 5px 5px; background-repeat: no-repeat;
         background-position: calc(100% - 15px) 12px, calc(100% - 10px) 12px; }
  .sel option { color: #31333f; background: #fff; }
  .ic { width: 30px; padding: 0; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; }
  .ic svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
  .ic.on { background: var(--accent); border-color: var(--accent); color: #fff; }
  .rng { display: inline-flex; align-items: center; gap: 6px; padding: 0 10px; }
  .rng input { width: 84px; accent-color: var(--accent); margin: 0; }
  .rng b { font-weight: 600; min-width: 34px; text-align: right; }
  .hide { display: none !important; }
  @media (max-width: 420px) { .rng input { width: 64px; } #tb { right: 8px; top: 44px; } }
  #wrap.bars #hint { bottom: auto; top: 44px; text-align: left; }
  @media (max-width: 420px) { #wrap.bars #hint { top: 82px; } }
</style></head>
<body><div id="wrap"><canvas id="gl"></canvas><canvas id="ov"></canvas>
<div id="tb" class="hide"></div><div id="tbr" class="hide"></div><div id="tbb" class="hide"></div><div id="hint"></div></div>
<script>
(function () {
"use strict";
var D = __DATA__;
function $(id) { return document.getElementById(id); }
var wrap = $("wrap"), cv = $("gl"), ov = $("ov"), hint = $("hint"), tb = $("tb"), tbr = $("tbr"), tbb = $("tbb");
var o2 = ov.getContext("2d");
var coarse = window.matchMedia && matchMedia("(pointer: coarse)").matches;
var mac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
hint.textContent = coarse ? "drag to rotate · pinch to zoom · double-tap to reset"
                          : "drag to rotate · " + (mac ? "⌘" : "Ctrl") + "+scroll or pinch to zoom · double-click to reset";
var hintTimer = null;
function flashHint() {  // a plain wheel scrolls the page; remind how to zoom instead
  hint.style.opacity = "1"; clearTimeout(hintTimer);
  hintTimer = setTimeout(function () { hint.style.opacity = D.toolbar ? "0" : ""; }, 1200);
}

/* ---------- vectors ---------- */
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function len(a) { return Math.sqrt(dot(a, a)); }
function norm(a) { var l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
function rgb(h) { return [parseInt(h.substr(1, 2), 16) / 255, parseInt(h.substr(3, 2), 16) / 255, parseInt(h.substr(5, 2), 16) / 255]; }
function perp(w) { var u = norm(cross(w, Math.abs(w[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])); return [u, cross(w, u)]; }

/* ---------- scene data (Å) ---------- */
var n = D.atoms.pos.length / 3, atoms = [];
for (var i = 0; i < n; i++) atoms.push({ p: D.atoms.pos.slice(3 * i, 3 * i + 3), c: rgb(D.atoms.color[i]), vdw: D.atoms.vdw[i], sym: (D.atoms.sym || [])[i] || "" });
var layers = (D.layers || []).map(function (l) {
  return { id: l.id, label: l.label, visible: l.visible !== false, labels: l.labels || [], buf: null,
           arrows: (l.arrows || []).map(function (a) { return { s: a.start, e: a.end, r: a.radius, c: rgb(a.color) }; }) };
});
var grids = D.grids || [], gridValues = [];
var POS = rgb((D.colors || {}).pos || "#e45756"), NEG = rgb((D.colors || {}).neg || "#4c78a8");
var STYLES = { "ball-stick": { scale: 0.3, min: 0.2, bond: 0.15 }, "stick": { scale: 0, min: 0, bond: 0.2 },
               "ball": { scale: 0.55, min: 0.2, bond: 0 }, "spacefill": { scale: 1.0, min: 0.3, bond: 0 } };
var state = { style: STYLES[D.style] ? D.style : "ball-stick", atomLabels: !!D.atomLabels,
              active: grids.length && D.active >= 0 && D.active < grids.length ? D.active : -1,
              iso: D.iso || 0.05, opacity: D.opacity === undefined ? 0.9 : D.opacity, spin: false };
function styleOf() { return STYLES[state.style]; }
function atomRadius(a) { var s = styleOf(); return s.scale ? Math.max(s.scale * a.vdw, s.min) : s.bond; }

/* ---------- remembered view ---------- */
var storeKey = D.key ? "pyfock-viewer:" + D.key : null, saved = null;
try { saved = storeKey ? JSON.parse(sessionStorage.getItem(storeKey) || "null") : null; } catch (err) { saved = null; }
if (saved) {
  if (STYLES[saved.style]) state.style = saved.style;
  state.atomLabels = !!saved.atomLabels;
  layers.forEach(function (l) { if (saved.layers && l.id in saved.layers) l.visible = !!saved.layers[l.id]; });
  if (saved.iso > 0) state.iso = saved.iso;
  if (saved.opacity > 0) state.opacity = saved.opacity;
  if (saved.focus === D.focus && saved.active < grids.length) state.active = saved.active;
}
var saveTimer = null;
function save() {
  if (!storeKey) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(function () {
    var vis = {}; layers.forEach(function (l) { vis[l.id] = l.visible; });
    try { sessionStorage.setItem(storeKey, JSON.stringify({ R: R, zoom: zoom, pan: pan, style: state.style, atomLabels: state.atomLabels,
      layers: vis, active: state.active, iso: state.iso, opacity: state.opacity, focus: D.focus })); } catch (err) {}
  }, 250);
}

/* ---------- triangle meshes ---------- */
function Mesh() { this.p = []; this.n = []; this.c = []; this.i = []; }
Mesh.prototype.v = function (p, q, c) {
  this.p.push(p[0], p[1], p[2]); this.n.push(q[0], q[1], q[2]); this.c.push(c[0], c[1], c[2]);
  return this.p.length / 3 - 1;
};
Mesh.prototype.t = function (a, b, c) { this.i.push(a, b, c); };

function icosphere(level) {
  var s = (1 + Math.sqrt(5)) / 2;
  var v = [[-1, s, 0], [1, s, 0], [-1, -s, 0], [1, -s, 0], [0, -1, s], [0, 1, s], [0, -1, -s], [0, 1, -s],
           [s, 0, -1], [s, 0, 1], [-s, 0, -1], [-s, 0, 1]].map(norm);
  var f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
           [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (var l = 0; l < level; l++) {
    var cache = {}, nf = [];
    var mid = function (a, b) {
      var k = a < b ? a + "_" + b : b + "_" + a;
      if (cache[k] === undefined) { v.push(norm(mul(add(v[a], v[b]), 0.5))); cache[k] = v.length - 1; }
      return cache[k];
    };
    f.forEach(function (t) {
      var ab = mid(t[0], t[1]), bc = mid(t[1], t[2]), ca = mid(t[2], t[0]);
      nf.push([t[0], ab, ca], [t[1], bc, ab], [t[2], ca, bc], [ab, bc, ca]);
    });
    f = nf;
  }
  return { v: v, f: f };
}
var SPHERE = icosphere(n <= 40 ? 3 : n <= 300 ? 2 : 1), SEG = n <= 300 ? 18 : 10;

function sphere(m, c0, r, col) {
  var b = m.p.length / 3;
  SPHERE.v.forEach(function (q) { m.v(add(c0, mul(q, r)), q, col); });
  SPHERE.f.forEach(function (t) { m.t(b + t[0], b + t[1], b + t[2]); });
}
function tube(m, a, b, r, col) {
  var d = sub(b, a), L = len(d); if (L < 1e-6) return;
  var w = mul(d, 1 / L), uv = perp(w), base = m.p.length / 3;
  for (var k = 0; k <= SEG; k++) {
    var t = 2 * Math.PI * k / SEG, q = add(mul(uv[0], Math.cos(t)), mul(uv[1], Math.sin(t)));
    m.v(add(a, mul(q, r)), q, col); m.v(add(b, mul(q, r)), q, col);
  }
  for (k = 0; k < SEG; k++) { var j = base + 2 * k; m.t(j, j + 1, j + 2); m.t(j + 1, j + 3, j + 2); }
}
function cone(m, a, b, r, col) {
  var d = sub(b, a), L = len(d); if (L < 1e-6) return;
  var w = mul(d, 1 / L), uv = perp(w), base = m.p.length / 3, k, q, t;
  for (k = 0; k <= SEG; k++) {
    t = 2 * Math.PI * k / SEG; q = add(mul(uv[0], Math.cos(t)), mul(uv[1], Math.sin(t)));
    var side = norm(add(mul(q, L), mul(w, r)));
    m.v(add(a, mul(q, r)), side, col); m.v(b, side, col);
  }
  for (k = 0; k < SEG; k++) m.t(base + 2 * k, base + 2 * k + 2, base + 2 * k + 1);
  var back = mul(w, -1), centre = m.v(a, back, col), ring = m.p.length / 3;
  for (k = 0; k <= SEG; k++) {
    t = 2 * Math.PI * k / SEG; q = add(mul(uv[0], Math.cos(t)), mul(uv[1], Math.sin(t)));
    m.v(add(a, mul(q, r)), back, col);
  }
  for (k = 0; k < SEG; k++) m.t(centre, ring + k + 1, ring + k);
}
function arrow(m, a) {
  var d = sub(a.e, a.s), L = len(d); if (L < 1e-6) return;
  var head = Math.min(0.25 * L, 6 * a.r);
  var neck = add(a.s, mul(d, (L - head) / L));
  tube(m, a.s, neck, a.r, a.c); cone(m, neck, a.e, 2.5 * a.r, a.c);
}
function solidMesh() {
  var m = new Mesh(), br = styleOf().bond;
  atoms.forEach(function (a) { sphere(m, a.p, atomRadius(a), a.c); });
  if (br > 0) D.atoms.bonds.forEach(function (b) {
    var A = atoms[b[0]], B = atoms[b[1]], mid = mul(add(A.p, B.p), 0.5);
    tube(m, A.p, mid, br, A.c); tube(m, mid, B.p, br, B.c);
  });
  return m;
}
function layerMesh(l) { var m = new Mesh(); l.arrows.forEach(function (a) { arrow(m, a); }); return m; }

/* ---------- isosurfaces (marching tetrahedra) ---------- */
function floats(b64) {
  var s = atob(b64), u = new Uint8Array(s.length);
  for (var k = 0; k < s.length; k++) u[k] = s.charCodeAt(k);
  return new Float32Array(u.buffer);
}
function inverseTranspose(A) {  // A rows are the voxel axes; returns M with grad_world = M * grad_index
  var a = A[0], b = A[1], c = A[2];
  var det = dot(a, cross(b, c)) || 1;
  return [mul(cross(b, c), 1 / det), mul(cross(c, a), 1 / det), mul(cross(a, b), 1 / det)];
}
function isosurface(g, V, iso, sign, col) {
  var m = new Mesh(), nx = g.dims[0], ny = g.dims[1], nz = g.dims[2], sx = ny * nz, sy = nz;
  var O = g.origin, A = g.axes, M = inverseTranspose(A);
  var C = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
  var T = [[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]];
  var val = new Float64Array(8), grads = new Array(8);
  function f(i, j, k) { return sign * V[i * sx + j * sy + k]; }
  function grad(i, j, k) {
    var i0 = Math.max(i - 1, 0), i1 = Math.min(i + 1, nx - 1), j0 = Math.max(j - 1, 0), j1 = Math.min(j + 1, ny - 1),
        k0 = Math.max(k - 1, 0), k1 = Math.min(k + 1, nz - 1);
    return [(f(i1, j, k) - f(i0, j, k)) / (i1 - i0), (f(i, j1, k) - f(i, j0, k)) / (j1 - j0), (f(i, j, k1) - f(i, j, k0)) / (k1 - k0)];
  }
  for (var i = 0; i < nx - 1; i++) for (var j = 0; j < ny - 1; j++) for (var k = 0; k < nz - 1; k++) {
    var lo = Infinity, hi = -Infinity, q;
    for (q = 0; q < 8; q++) {
      var x = f(i + C[q][0], j + C[q][1], k + C[q][2]); val[q] = x; grads[q] = null;
      if (x < lo) lo = x; if (x > hi) hi = x;
    }
    if (hi < iso || lo >= iso) continue;
    var edge = function (p, r) {
      var t = (iso - val[p]) / (val[r] - val[p]);
      if (!grads[p]) grads[p] = grad(i + C[p][0], j + C[p][1], k + C[p][2]);
      if (!grads[r]) grads[r] = grad(i + C[r][0], j + C[r][1], k + C[r][2]);
      var x = i + C[p][0] + t * (C[r][0] - C[p][0]), y = j + C[p][1] + t * (C[r][1] - C[p][1]), z = k + C[p][2] + t * (C[r][2] - C[p][2]);
      var gi = add(grads[p], mul(sub(grads[r], grads[p]), t));
      var pos = add(O, add(mul(A[0], x), add(mul(A[1], y), mul(A[2], z))));
      var gw = add(mul(M[0], gi[0]), add(mul(M[1], gi[1]), mul(M[2], gi[2])));
      return m.v(pos, mul(norm(gw), -1), col);
    };
    for (var e = 0; e < 6; e++) {
      var tt = T[e], ins = [], outs = [];
      for (q = 0; q < 4; q++) (val[tt[q]] >= iso ? ins : outs).push(tt[q]);
      if (ins.length === 1) m.t(edge(ins[0], outs[0]), edge(ins[0], outs[1]), edge(ins[0], outs[2]));
      else if (ins.length === 3) m.t(edge(outs[0], ins[0]), edge(outs[0], ins[1]), edge(outs[0], ins[2]));
      else if (ins.length === 2) {
        var a1 = edge(ins[0], outs[0]), b1 = edge(ins[0], outs[1]), c1 = edge(ins[1], outs[1]), d1 = edge(ins[1], outs[0]);
        m.t(a1, b1, c1); m.t(a1, c1, d1);
      }
    }
  }
  return m;
}
function surfaceMeshes() {
  if (state.active < 0) return [];
  var g = grids[state.active];
  if (!gridValues[state.active]) gridValues[state.active] = floats(g.data);
  var V = gridValues[state.active], out = [isosurface(g, V, state.iso, 1, POS)];
  if (g.signed) out.push(isosurface(g, V, state.iso, -1, NEG));
  return out;
}

/* ---------- camera ---------- */
var R0 = D.rotation && D.rotation.length === 9 ? D.rotation.slice() : [1, 0, 0, 0, 1, 0, 0, 0, 1];
var R = R0.slice(), zoom = 1, pan = [0, 0], FOV = 30 * Math.PI / 180, view = { c: [0, 0, 0], r: 1 };
if (saved && saved.R && saved.R.length === 9) { R = saved.R.slice(); zoom = saved.zoom || 1; pan = saved.pan || [0, 0]; }
function fit(meshes) {
  var pts = [];
  layers.forEach(function (l) { l.arrows.forEach(function (a) { pts.push(a.s, a.e); }); l.labels.forEach(function (lb) { pts.push(lb.pos); }); });
  var lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  function take(x, y, z) { lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z);
                           hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); hi[2] = Math.max(hi[2], z); }
  meshes.forEach(function (m) { for (var k = 0; k < m.p.length; k += 3) take(m.p[k], m.p[k + 1], m.p[k + 2]); });
  pts.forEach(function (p) { take(p[0], p[1], p[2]); });
  if (lo[0] === Infinity) { view = { c: [0, 0, 0], r: 1 }; return; }
  var c = mul(add(lo, hi), 0.5), r = 0;
  meshes.forEach(function (m) { for (var k = 0; k < m.p.length; k += 3) r = Math.max(r, len(sub([m.p[k], m.p[k + 1], m.p[k + 2]], c))); });
  pts.forEach(function (p) { r = Math.max(r, len(sub(p, c))); });
  view = { c: c, r: Math.max(r, 0.8) };
}
function hasLabels() { return state.atomLabels || layers.some(function (l) { return l.visible && l.labels.length; }); }
function rotate(dx, dy) {
  var ang = 0.008 * Math.sqrt(dx * dx + dy * dy); if (!ang) return;
  var ax = norm([dy, dx, 0]), c = Math.cos(ang), s = Math.sin(ang), t = 1 - c, x = ax[0], y = ax[1], z = ax[2];
  var Q = [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c];
  var out = [];
  for (var r = 0; r < 3; r++) for (var col = 0; col < 3; col++) out.push(Q[3 * r] * R[col] + Q[3 * r + 1] * R[3 + col] + Q[3 * r + 2] * R[6 + col]);
  var r0 = norm(out.slice(0, 3)), r1 = norm(sub(out.slice(3, 6), mul(r0, dot(r0, out.slice(3, 6))))), r2 = cross(r0, r1);
  R = r0.concat(r1, r2);
}
function frame() {
  var W = wrap.clientWidth || 1, H = wrap.clientHeight || 1, aspect = W / H;
  var half = Math.atan(Math.tan(FOV / 2) * Math.min(1, aspect));
  var dist = view.r / Math.sin(half) * (hasLabels() ? 1.15 : 1.06) / zoom;
  return { W: W, H: H, aspect: aspect, dist: dist, f: 1 / Math.tan(FOV / 2),
           near: Math.max(dist * 0.02, dist - 2 * view.r), far: dist + 2 * view.r + 1 };
}
function toView(p, F) {
  var q = sub(p, view.c);
  return [R[0] * q[0] + R[1] * q[1] + R[2] * q[2] + pan[0], R[3] * q[0] + R[4] * q[1] + R[5] * q[2] + pan[1], R[6] * q[0] + R[7] * q[1] + R[8] * q[2] - F.dist];
}
function toScreen(v, F) {  // view space -> CSS pixels; also pixels per Å at that depth
  var w = -v[2]; if (w <= 1e-6) return null;
  return { x: (F.f / F.aspect * v[0] / w + 1) * F.W / 2, y: (1 - F.f * v[1] / w) * F.H / 2, s: F.f * F.H / 2 / w };
}

/* ---------- theme ---------- */
var dark = true, themeRead = false;
function readTheme() {
  try {
    var doc = window.parent.document;
    var nodes = [doc.querySelector(".stApp"), doc.querySelector("[data-testid='stAppViewContainer']"), doc.body, doc.documentElement];
    for (var k = 0; k < nodes.length; k++) {
      if (!nodes[k]) continue;
      var m = getComputedStyle(nodes[k]).backgroundColor.match(/[\d.]+/g);
      if (m && m.length >= 3 && (m.length < 4 || parseFloat(m[3]) > 0.5))
        return 0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2] < 128;
    }
  } catch (err) { /* not reachable: fall back to the browser setting */ }
  return !!(window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches);
}
function updateTheme() {
  var d = readTheme();
  if (d !== dark || !themeRead) {
    dark = d; themeRead = true;
    wrap.style.setProperty("--fg", dark ? "#fafafa" : "#31333f");
    wrap.style.setProperty("--chip", dark ? "rgba(14, 17, 23, 0.72)" : "rgba(255, 255, 255, 0.86)");
    request();
  }
}

/* ---------- WebGL ---------- */
var gl = null;
try {
  var opts = { antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true };
  gl = cv.getContext("webgl", opts) || cv.getContext("experimental-webgl", opts);
} catch (err) { gl = null; }
var uintIndex = gl && gl.getExtension("OES_element_index_uint");
var prog, loc = {};
if (gl) {
  var vs = "attribute vec3 aP; attribute vec3 aN; attribute vec3 aC;" +
    "uniform mat3 uR; uniform vec3 uCen; uniform vec3 uOff; uniform mat4 uProj;" +
    "varying vec3 vN; varying vec3 vC; varying vec3 vV;" +
    "void main(){ vec3 p = uR * (aP - uCen) + uOff; vV = p; vN = uR * aN; vC = aC; gl_Position = uProj * vec4(p, 1.0); }";
  var fs = "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n" +
    "varying vec3 vN; varying vec3 vC; varying vec3 vV; uniform float uAlpha;" +
    "void main(){ vec3 nn = normalize(vN); vec3 e = normalize(-vV); if (dot(nn, e) < 0.0) nn = -nn;" +
    " vec3 L = normalize(vec3(-0.45, 0.6, 1.0)); float diff = max(dot(nn, L), 0.0);" +
    " float spec = pow(max(dot(nn, normalize(L + e)), 0.0), 48.0);" +
    " float rim = 1.0 - max(dot(nn, e), 0.0);" +
    " vec3 col = vC * (0.3 + 0.7 * diff) + vec3(0.3) * spec;" +
    " col *= 1.0 - 0.38 * pow(rim, 2.2);" +
    " gl_FragColor = vec4(col * uAlpha, uAlpha); }";
  var compile = function (type, src) {
    var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  try {
    prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    ["aP", "aN", "aC"].forEach(function (a) { loc[a] = gl.getAttribLocation(prog, a); });
    ["uR", "uCen", "uOff", "uProj", "uAlpha"].forEach(function (u) { loc[u] = gl.getUniformLocation(prog, u); });
  } catch (err) { gl = null; }
}
function upload(m, alpha) {
  var count = m.i.length, p = m.p, q = m.n, c = m.c, idx = null;
  if (!gl || !count) return null;
  if (uintIndex || p.length / 3 < 65536) idx = uintIndex ? new Uint32Array(m.i) : new Uint16Array(m.i);
  else {  // no 32-bit indices: expand to plain triangles
    var P = [], Q = [], Cc = [];
    m.i.forEach(function (v) { P.push(p[3 * v], p[3 * v + 1], p[3 * v + 2]); Q.push(q[3 * v], q[3 * v + 1], q[3 * v + 2]); Cc.push(c[3 * v], c[3 * v + 1], c[3 * v + 2]); });
    p = P; q = Q; c = Cc;
  }
  var mk = function (data, target, Type) { var b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, new Type(data), gl.STATIC_DRAW); return b; };
  return { p: mk(p, gl.ARRAY_BUFFER, Float32Array), n: mk(q, gl.ARRAY_BUFFER, Float32Array), c: mk(c, gl.ARRAY_BUFFER, Float32Array),
           i: idx ? mk(idx, gl.ELEMENT_ARRAY_BUFFER, idx.constructor) : null, count: count,
           type: idx instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, alpha: alpha };
}
function release(b) { if (gl && b) [b.p, b.n, b.c, b.i].forEach(function (x) { if (x) gl.deleteBuffer(x); }); }

var solidBuf = null, surfBufs = [];
function rebuildSolid() { release(solidBuf); var m = solidMesh(); solidBuf = upload(m, 1); return m; }
function rebuildLayers() { layers.forEach(function (l) { release(l.buf); l.buf = upload(layerMesh(l), 1); }); }
function rebuildSurfaces() {
  surfBufs.forEach(release); surfBufs = [];
  if (!gl) return [];
  var meshes = surfaceMeshes();
  surfBufs = meshes.map(function (m) { return upload(m, state.opacity); }).filter(Boolean);
  return meshes;
}
function refit() { fit([solidMesh()].concat(gl ? surfaceMeshes() : [])); }

function drawGL(F) {
  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  var w = Math.round(F.W * dpr), h = Math.round(F.H * dpr);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(prog); gl.enable(gl.DEPTH_TEST);
  var a = F.f / F.aspect, nf = 1 / (F.near - F.far);
  gl.uniformMatrix4fv(loc.uProj, false, [a, 0, 0, 0, 0, F.f, 0, 0, 0, 0, (F.far + F.near) * nf, -1, 0, 0, 2 * F.far * F.near * nf, 0]);
  gl.uniformMatrix3fv(loc.uR, false, [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
  gl.uniform3fv(loc.uCen, view.c); gl.uniform3fv(loc.uOff, [pan[0], pan[1], -F.dist]);
  function paint(b, alpha) {
    gl.uniform1f(loc.uAlpha, alpha);
    [["p", "aP"], ["n", "aN"], ["c", "aC"]].forEach(function (pair) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b[pair[0]]); gl.enableVertexAttribArray(loc[pair[1]]);
      gl.vertexAttribPointer(loc[pair[1]], 3, gl.FLOAT, false, 0, 0);
    });
    if (b.i) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.i); gl.drawElements(gl.TRIANGLES, b.count, b.type, 0); }
    else gl.drawArrays(gl.TRIANGLES, 0, b.count);
  }
  var solids = [solidBuf].concat(layers.filter(function (l) { return l.visible; }).map(function (l) { return l.buf; })).filter(Boolean);
  gl.disable(gl.BLEND); gl.depthMask(true); gl.depthFunc(gl.LESS);
  solids.forEach(function (b) { paint(b, 1); });
  if (surfBufs.length) {
    var alpha = Math.max(0.05, Math.min(1, state.opacity));
    if (alpha >= 0.999) surfBufs.forEach(function (b) { paint(b, 1); });
    else {
      // Depth pre-pass, then blend only the nearest surface layer: atoms show through the
      // isosurface, but a lobe behind another one is not painted over it.
      gl.colorMask(false, false, false, false); surfBufs.forEach(function (b) { paint(b, alpha); });
      gl.colorMask(true, true, true, true); gl.depthMask(false); gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      surfBufs.forEach(function (b) { paint(b, alpha); });
      gl.disable(gl.BLEND); gl.depthMask(true); gl.depthFunc(gl.LESS);
    }
  }
}

/* ---------- 2D fallback (no WebGL): depth-sorted discs and sticks ---------- */
function shade(c, k) { return "rgb(" + Math.round(255 * Math.min(1, c[0] * k)) + "," + Math.round(255 * Math.min(1, c[1] * k)) + "," + Math.round(255 * Math.min(1, c[2] * k)) + ")"; }
function draw2D(F) {
  var items = [], br = styleOf().bond;
  atoms.forEach(function (a) { var v = toView(a.p, F); items.push({ z: v[2], kind: 0, v: v, a: a }); });
  if (br > 0) D.atoms.bonds.forEach(function (b) {
    var A = atoms[b[0]], B = atoms[b[1]], m = mul(add(A.p, B.p), 0.5);
    [[A, m], [B, m]].forEach(function (h) { var v1 = toView(h[0].p, F), v2 = toView(h[1], F); items.push({ z: (v1[2] + v2[2]) / 2 - 0.01, kind: 1, v1: v1, v2: v2, c: h[0].c, r: br }); });
  });
  layers.forEach(function (l) { if (l.visible) l.arrows.forEach(function (a) { var v1 = toView(a.s, F), v2 = toView(a.e, F); items.push({ z: Math.max(v1[2], v2[2]), kind: 2, v1: v1, v2: v2, c: a.c, r: a.r }); }); });
  items.sort(function (x, y) { return x.z - y.z; });
  items.forEach(function (it) {
    if (it.kind === 0) {
      var s = toScreen(it.v, F); if (!s) return;
      var rr = atomRadius(it.a) * s.s, g = o2.createRadialGradient(s.x - 0.35 * rr, s.y - 0.35 * rr, 0.1 * rr, s.x, s.y, rr);
      g.addColorStop(0, shade(it.a.c, 1.35)); g.addColorStop(0.6, shade(it.a.c, 0.95)); g.addColorStop(1, shade(it.a.c, 0.55));
      o2.fillStyle = g; o2.beginPath(); o2.arc(s.x, s.y, rr, 0, 2 * Math.PI); o2.fill();
    } else {
      var s1 = toScreen(it.v1, F), s2 = toScreen(it.v2, F); if (!s1 || !s2) return;
      var col = shade(it.c, it.kind === 1 ? 0.9 : 1);
      o2.strokeStyle = col; o2.lineCap = "round"; o2.lineWidth = Math.max(1, 2 * it.r * (s1.s + s2.s) / 2);
      o2.beginPath(); o2.moveTo(s1.x, s1.y); o2.lineTo(s2.x, s2.y); o2.stroke();
      if (it.kind === 2) {
        var dx = s2.x - s1.x, dy = s2.y - s1.y, L = Math.sqrt(dx * dx + dy * dy) || 1, hw = 3 * o2.lineWidth;
        o2.fillStyle = col; o2.beginPath(); o2.moveTo(s2.x + dx / L * hw, s2.y + dy / L * hw);
        o2.lineTo(s2.x - dy / L * hw, s2.y + dx / L * hw); o2.lineTo(s2.x + dy / L * hw, s2.y - dx / L * hw); o2.fill();
      }
    }
  });
}

/* ---------- drawing ---------- */
var pending = false;
function request() { if (!pending) { pending = true; requestAnimationFrame(draw); } }
function text(t, x, y, size, color) {
  o2.font = "600 " + size + "px system-ui, -apple-system, 'Segoe UI', sans-serif";
  o2.textAlign = "center"; o2.textBaseline = "middle"; o2.lineWidth = 3; o2.lineJoin = "round";
  o2.strokeStyle = dark ? "rgba(0,0,0,0.55)" : "rgba(255,255,255,0.85)";
  o2.strokeText(t, x, y); o2.fillStyle = color; o2.fillText(t, x, y);
}
function drawNow() {
  var F = frame(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  var w = Math.round(F.W * dpr), h = Math.round(F.H * dpr);
  if (ov.width !== w || ov.height !== h) { ov.width = w; ov.height = h; }
  o2.setTransform(dpr, 0, 0, dpr, 0, 0); o2.clearRect(0, 0, F.W, F.H);
  if (gl) drawGL(F); else draw2D(F);
  if (!gl && state.active >= 0) {
    o2.fillStyle = dark ? "rgba(250,250,250,0.8)" : "rgba(49,51,63,0.8)"; o2.font = "13px sans-serif"; o2.textAlign = "left";
    o2.fillText("Isosurfaces need WebGL, which this browser does not provide.", 12, F.H - 28);
  }
  if (state.atomLabels) atoms.forEach(function (a, k) {
    var s = toScreen(toView(a.p, F), F); if (!s) return;
    var off = 0.55 * atomRadius(a) * s.s;
    text(a.sym + (k + 1), s.x + off, s.y - off, 12, dark ? "#fafafa" : "#31333f");
  });
  layers.forEach(function (l) {
    if (!l.visible) return;
    l.labels.forEach(function (lb) { var s = toScreen(toView(lb.pos, F), F); if (s) text(lb.text, s.x, s.y, lb.size, lb.color); });
  });
}
function draw() {
  pending = false;
  if (state.spin) { rotate(1.6, 0); request(); }
  drawNow();
}

/* ---------- toolbar ---------- */
var ICONS = {
  spin: '<svg viewBox="0 0 24 24"><path d="M20 12a8 8 0 1 1-2.4-5.7"/><path d="M20 4v5h-5"/></svg>',
  reset: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3.5"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg>',
  png: '<svg viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="13" rx="2.5"/><circle cx="12" cy="13.5" r="3.5"/><path d="M8.5 7l1.6-2.5h3.8L15.5 7"/></svg>'
};
function make(tag, cls, html, title) {
  var e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html;
  if (title) { e.title = title; e.setAttribute("aria-label", title); }
  return e;
}
var spinBtn = null, isoBox = null, opBox = null, isoText = null;
function syncToolbar() {
  if (!D.toolbar) return;
  [].forEach.call(tb.querySelectorAll("[data-layer]"), function (b) {
    var l = layers.filter(function (x) { return x.id === b.getAttribute("data-layer"); })[0];
    b.classList.toggle("on", !!(l && l.visible));
  });
  var lab = tb.querySelector("[data-labels]"); if (lab) lab.classList.toggle("on", state.atomLabels);
  if (spinBtn) spinBtn.classList.toggle("on", state.spin);
  if (isoBox) { isoBox.classList.toggle("hide", state.active < 0); opBox.classList.toggle("hide", state.active < 0); }
  if (isoText) isoText.textContent = state.iso >= 0.01 ? state.iso.toFixed(3).replace(/0+$/, "").replace(/\.$/, "") : state.iso.toPrecision(2);
}
var surfTimer = null;
function scheduleSurfaces() {
  if (surfTimer) return;
  surfTimer = requestAnimationFrame(function () { surfTimer = null; rebuildSurfaces(); request(); });
}
function buildToolbar() {
  tb.classList.remove("hide"); tbr.classList.remove("hide");
  // With the toolbar, show the how-to hint below the buttons for a few seconds only.
  wrap.classList.add("bars"); hint.style.opacity = "1";
  setTimeout(function () { hint.style.opacity = "0"; }, 6000);
  var style = make("select", "sel", undefined, "Display style");
  [["ball-stick", "Ball & stick"], ["stick", "Sticks"], ["ball", "Balls"], ["spacefill", "Spacefill"]].forEach(function (o) {
    var opt = make("option", "", o[1]); opt.value = o[0]; style.appendChild(opt);
  });
  style.value = state.style;
  style.addEventListener("change", function () { state.style = style.value; rebuildSolid(); request(); save(); });
  tb.appendChild(style);
  var lab = make("button", "chip", "Labels", "Show element labels and atom numbers"); lab.setAttribute("data-labels", "1");
  lab.addEventListener("click", function () { state.atomLabels = !state.atomLabels; syncToolbar(); request(); save(); });
  tb.appendChild(lab);
  layers.forEach(function (l) {
    var b = make("button", "chip", l.label, "Show or hide " + l.label.toLowerCase()); b.setAttribute("data-layer", l.id);
    b.addEventListener("click", function () { l.visible = !l.visible; syncToolbar(); request(); save(); });
    tb.appendChild(b);
  });
  if (grids.length) {
    tbb.classList.remove("hide");
    var surf = make("select", "sel", undefined, "Orbital or density surface");
    var none = make("option", "", "No surface"); none.value = "-1"; surf.appendChild(none);
    grids.forEach(function (g, k) { var o = make("option", "", g.name); o.value = String(k); surf.appendChild(o); });
    surf.value = String(state.active);
    surf.addEventListener("change", function () { state.active = parseInt(surf.value, 10); rebuildSurfaces(); syncToolbar(); request(); save(); });
    tbb.appendChild(surf);
    isoBox = make("label", "rng", "", "Isovalue (logarithmic slider)");
    isoBox.appendChild(document.createTextNode("iso"));
    var iso = make("input"); iso.type = "range"; iso.min = "-3"; iso.max = "0"; iso.step = "0.01"; iso.value = String(Math.log10(state.iso));
    isoText = make("b"); isoBox.appendChild(iso); isoBox.appendChild(isoText);
    iso.addEventListener("input", function () { state.iso = Math.pow(10, parseFloat(iso.value)); syncToolbar(); scheduleSurfaces(); save(); });
    tbb.appendChild(isoBox);
    opBox = make("label", "rng", "", "Surface opacity");
    opBox.appendChild(document.createTextNode("opacity"));
    var op = make("input"); op.type = "range"; op.min = "0.1"; op.max = "1"; op.step = "0.05"; op.value = String(state.opacity);
    opBox.appendChild(op);
    op.addEventListener("input", function () { state.opacity = parseFloat(op.value); request(); save(); });
    tbb.appendChild(opBox);
  }
  spinBtn = make("button", "ic", ICONS.spin, "Spin");
  spinBtn.addEventListener("click", function () { state.spin = !state.spin; syncToolbar(); request(); });
  var resetBtn = make("button", "ic", ICONS.reset, "Reset view");
  resetBtn.addEventListener("click", reset);
  var pngBtn = make("button", "ic", ICONS.png, "Save image (PNG)");
  pngBtn.addEventListener("click", snapshot);
  tbr.appendChild(spinBtn); tbr.appendChild(resetBtn); tbr.appendChild(pngBtn);
  [tb, tbr, tbb].forEach(function (bar) {
    ["pointerdown", "dblclick", "wheel"].forEach(function (ev) { bar.addEventListener(ev, function (e) { e.stopPropagation(); }, { passive: true }); });
  });
  syncToolbar();
}
function snapshot() {
  drawNow();
  var c = document.createElement("canvas"); c.width = ov.width; c.height = ov.height;
  var x = c.getContext("2d");
  if (gl) x.drawImage(cv, 0, 0, c.width, c.height);
  x.drawImage(ov, 0, 0);
  var a = document.createElement("a"); a.download = (D.name || "pyfock-view") + ".png"; a.href = c.toDataURL("image/png");
  document.body.appendChild(a); a.click(); a.remove();
}
function reset() { R = R0.slice(); zoom = 1; pan = [0, 0]; state.spin = false; refit(); syncToolbar(); request(); save(); }

/* ---------- input ---------- */
var pointers = {}, moved = 0, lastTap = 0;
function count() { return Object.keys(pointers).length; }
function panBy(dx, dy) {
  var F = frame(), perPx = 2 * F.dist * Math.tan(FOV / 2) / F.H;
  pan[0] += dx * perPx; pan[1] -= dy * perPx;
}
function zoomBy(k) { zoom = Math.max(0.2, Math.min(25, zoom * k)); }
wrap.addEventListener("pointerdown", function (e) {
  try { wrap.setPointerCapture(e.pointerId); } catch (err) {}
  pointers[e.pointerId] = [e.clientX, e.clientY]; moved = 0; wrap.style.cursor = "grabbing";
  if (state.spin) { state.spin = false; syncToolbar(); }
});
wrap.addEventListener("pointermove", function (e) {
  var prev = pointers[e.pointerId]; if (!prev) return;
  var cur = [e.clientX, e.clientY], dx = cur[0] - prev[0], dy = cur[1] - prev[1];
  if (count() === 1) {
    moved += Math.abs(dx) + Math.abs(dy);
    if (e.shiftKey || e.buttons === 2 || e.buttons === 4) panBy(dx, dy); else rotate(dx, dy);
  } else {
    var ids = Object.keys(pointers), other = pointers[ids[0] == e.pointerId ? ids[1] : ids[0]];
    var d0 = Math.hypot(prev[0] - other[0], prev[1] - other[1]), d1 = Math.hypot(cur[0] - other[0], cur[1] - other[1]);
    if (d0 > 0) zoomBy(d1 / d0);
    panBy(dx / 2, dy / 2); moved += 20;
  }
  pointers[e.pointerId] = cur; request();
});
function releasePointer(e) {
  if (!pointers[e.pointerId]) return;
  delete pointers[e.pointerId]; wrap.style.cursor = "grab"; save();
  if (e.pointerType === "touch" && moved < 8 && count() === 0) {
    var now = Date.now();
    if (now - lastTap < 320) { reset(); lastTap = 0; } else lastTap = now;
  }
}
wrap.addEventListener("pointerup", releasePointer);
wrap.addEventListener("pointercancel", releasePointer);
wrap.addEventListener("dblclick", reset);
wrap.addEventListener("contextmenu", function (e) { e.preventDefault(); });
wrap.addEventListener("wheel", function (e) {
  // Only Ctrl/Cmd+wheel (also what a trackpad pinch sends) zooms; a plain wheel keeps scrolling the page.
  if (!(e.ctrlKey || e.metaKey)) { flashHint(); return; }
  e.preventDefault(); zoomBy(Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.01))); request(); save();
}, { passive: false });
var gestureScale = 1;  // Safari's trackpad pinch
wrap.addEventListener("gesturestart", function (e) { e.preventDefault(); gestureScale = 1; });
wrap.addEventListener("gesturechange", function (e) {
  e.preventDefault(); if (count() >= 2) return;  // a touch pinch is handled by the pointer events
  zoomBy(e.scale / gestureScale); gestureScale = e.scale; request();
});
if (window.ResizeObserver) new ResizeObserver(request).observe(wrap); else window.addEventListener("resize", request);

/* ---------- start ---------- */
var firstSolid = rebuildSolid();
rebuildLayers();
var firstSurfaces = rebuildSurfaces();
fit([firstSolid].concat(firstSurfaces));
if (D.toolbar) buildToolbar();
updateTheme();
request();
setInterval(updateTheme, 1000);
})();
</script></body></html>
"""
