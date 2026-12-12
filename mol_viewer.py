"""A small, self-contained 3D molecule viewer for the PyFock GUI.

Plain WebGL and JavaScript inlined into the page: no JavaScript libraries, nothing fetched
from the internet, so it works the same on the hosted app and on a local
`streamlit run` (Windows, macOS, Linux), offline included. Python needs only numpy and ASE,
which the GUI already uses. The background is transparent and labels follow the app's
light or dark theme, so the viewer blends into either. Browsers without WebGL get a simple
2D drawing of the structure instead.

Usage:
    show(atoms_html(atoms, style="ball-stick"), height=420)
    show(cube_html(cube_text, isovalue=0.05, opacity=0.9, signed=True), height=380)
"""
import base64
import json
from io import StringIO

import numpy as np
import streamlit.components.v1 as components
from ase.data import covalent_radii, vdw_radii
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
        "bonds": _bonds(numbers, positions),
    }, _initial_rotation(positions)


def _vector_list(vector):
    return [round(float(value), 5) for value in np.asarray(vector, dtype=float).ravel()[:3]]


def atoms_html(atoms, style="ball-stick", arrows=(), labels=()):
    """Viewer for an ASE Atoms object.

    arrows: dicts with start, end (Å), and optional radius, color.
    labels: dicts with pos (Å), text, and optional color, size (px).
    """
    atom_data, rotation = _atom_payload(atoms.get_atomic_numbers(), atoms.get_positions())
    payload = {
        "style": style,
        "atoms": atom_data,
        "rotation": rotation.ravel().tolist(),
        "arrows": [
            {"start": _vector_list(a["start"]), "end": _vector_list(a["end"]),
             "radius": float(a.get("radius", 0.07)), "color": a.get("color", ARROW_COLOR)}
            for a in arrows
        ],
        "labels": [
            {"pos": _vector_list(label["pos"]), "text": str(label["text"]),
             "color": label.get("color", ARROW_COLOR), "size": int(label.get("size", 15))}
            for label in labels
        ],
    }
    return _page(payload)


def xyz_html(xyz_text, style="ball-stick"):
    from ase.io import read
    return atoms_html(read(StringIO(xyz_text.strip() + "\n"), format="xyz"), style=style)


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


def cube_html(cube_text, isovalue, opacity=0.9, signed=True, style="ball-stick"):
    """Viewer for a Gaussian cube file with isosurfaces at +isovalue (and -isovalue if signed)."""
    cube = _parse_cube(cube_text)
    atom_data, rotation = _atom_payload(cube["numbers"], cube["positions"])
    # Start tilted: face-on, a lobe in front of the molecular plane would hide the one behind it.
    rotation = _tilt(40, 20) @ rotation
    surfaces = [{"iso": abs(float(isovalue)), "sign": 1, "color": POSITIVE_LOBE_COLOR}]
    if signed:
        surfaces.append({"iso": abs(float(isovalue)), "sign": -1, "color": NEGATIVE_LOBE_COLOR})
    payload = {
        "style": style,
        "atoms": atom_data,
        "rotation": rotation.ravel().tolist(),
        "arrows": [],
        "labels": [],
        "grid": {
            "dims": cube["dims"],
            "origin": _vector_list(cube["origin"]),
            "axes": [_vector_list(axis) for axis in cube["axes"]],
            "data": base64.b64encode(cube["values"].astype("<f4").tobytes()).decode("ascii"),
        },
        "surfaces": surfaces,
        "opacity": float(opacity),
    }
    return _page(payload)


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
          touch-action: none; user-select: none; -webkit-user-select: none; }
  canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }
  #hint { position: absolute; left: 10px; right: 10px; bottom: 6px; font-size: 11px; opacity: 0.6;
          text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
          pointer-events: none; transition: opacity 0.3s; }
</style></head>
<body><div id="wrap"><canvas id="gl"></canvas><canvas id="ov"></canvas><div id="hint"></div></div>
<script>
(function () {
"use strict";
var D = __DATA__;
var wrap = document.getElementById("wrap"), cv = document.getElementById("gl"),
    ov = document.getElementById("ov"), hint = document.getElementById("hint");
var o2 = ov.getContext("2d");
var coarse = window.matchMedia && matchMedia("(pointer: coarse)").matches;
var mac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
hint.textContent = coarse ? "drag to rotate · pinch to zoom · double-tap to reset"
                          : "drag to rotate · " + (mac ? "⌘" : "Ctrl") + "+scroll or pinch to zoom · double-click to reset";
var hintTimer = null;
function flashHint() {  // a plain wheel scrolls the page; remind how to zoom instead
  hint.style.opacity = "1"; clearTimeout(hintTimer);
  hintTimer = setTimeout(function () { hint.style.opacity = ""; }, 1200);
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

/* ---------- scene (Å) ---------- */
var style = D.style || "ball-stick";
var n = D.atoms.pos.length / 3, atoms = [];
var bondR = style === "stick" ? 0.2 : 0.15;
for (var i = 0; i < n; i++) {
  var r = style === "stick" ? bondR : Math.max((style === "ball" ? 0.55 : 0.3) * D.atoms.vdw[i], 0.2);
  atoms.push({ p: D.atoms.pos.slice(3 * i, 3 * i + 3), c: rgb(D.atoms.color[i]), r: r });
}
var bonds = style === "ball" ? [] : D.atoms.bonds;
var arrows = (D.arrows || []).map(function (a) { return { s: a.start, e: a.end, r: a.radius, c: rgb(a.color) }; });
var labels = D.labels || [];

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
  var head = Math.min(0.25 * L, 6 * a.r) ;
  var neck = add(a.s, mul(d, (L - head) / L));
  tube(m, a.s, neck, a.r, a.c); cone(m, neck, a.e, 2.5 * a.r, a.c);
}

var solid = new Mesh();
atoms.forEach(function (a) { sphere(solid, a.p, a.r, a.c); });
bonds.forEach(function (b) {
  var A = atoms[b[0]], B = atoms[b[1]], m = mul(add(A.p, B.p), 0.5);
  tube(solid, A.p, m, bondR, A.c); tube(solid, m, B.p, bondR, B.c);
});
arrows.forEach(function (a) { arrow(solid, a); });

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

/* ---------- framing ---------- */
function bounds(meshes, extra) {
  var lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  function take(x, y, z) { lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z);
                           hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); hi[2] = Math.max(hi[2], z); }
  meshes.forEach(function (m) { for (var k = 0; k < m.p.length; k += 3) take(m.p[k], m.p[k + 1], m.p[k + 2]); });
  extra.forEach(function (p) { take(p[0], p[1], p[2]); });
  if (lo[0] === Infinity) return { c: [0, 0, 0], r: 1 };
  var c = mul(add(lo, hi), 0.5), r = 0;
  meshes.forEach(function (m) { for (var k = 0; k < m.p.length; k += 3) r = Math.max(r, len(sub([m.p[k], m.p[k + 1], m.p[k + 2]], c))); });
  extra.forEach(function (p) { r = Math.max(r, len(sub(p, c))); });
  return { c: c, r: Math.max(r, 0.8) };
}

/* ---------- camera ---------- */
var R0 = D.rotation && D.rotation.length === 9 ? D.rotation.slice() : [1, 0, 0, 0, 1, 0, 0, 0, 1];
var R, zoom, pan, FOV = 30 * Math.PI / 180, view = { c: [0, 0, 0], r: 1 };
function reset() { R = R0.slice(); zoom = 1; pan = [0, 0]; request(); }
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
  var dist = view.r / Math.sin(half) * (labels.length ? 1.15 : 1.06) / zoom;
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
var dark = true;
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
  if (d !== dark || hint.style.color === "") {
    dark = d; hint.style.color = dark ? "rgba(250,250,250,0.75)" : "rgba(49,51,63,0.75)"; request();
  }
}

/* ---------- WebGL ---------- */
var gl = null;
try { gl = cv.getContext("webgl", { antialias: true, alpha: true, premultipliedAlpha: true }) || cv.getContext("experimental-webgl"); } catch (err) { gl = null; }
var uintIndex = gl && gl.getExtension("OES_element_index_uint");
var prog, loc = {}, buffers = [];

var surfaces = [];
if (D.grid && gl) {
  var V = floats(D.grid.data);
  surfaces = (D.surfaces || []).map(function (s) { return isosurface(D.grid, V, s.iso, s.sign, rgb(s.color)); });
}
view = bounds([solid].concat(surfaces), labels.map(function (l) { return l.pos; }));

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
  if (!count) return null;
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
if (gl) {
  var opacity = D.opacity === undefined ? 1 : Math.max(0.05, Math.min(1, D.opacity));
  buffers.push(upload(solid, 1));
  surfaces.forEach(function (m) { buffers.push(upload(m, opacity)); });
  buffers = buffers.filter(Boolean);
}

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
  function paint(b) {
    gl.uniform1f(loc.uAlpha, b.alpha);
    [["p", "aP"], ["n", "aN"], ["c", "aC"]].forEach(function (pair) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b[pair[0]]); gl.enableVertexAttribArray(loc[pair[1]]);
      gl.vertexAttribPointer(loc[pair[1]], 3, gl.FLOAT, false, 0, 0);
    });
    if (b.i) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.i); gl.drawElements(gl.TRIANGLES, b.count, b.type, 0); }
    else gl.drawArrays(gl.TRIANGLES, 0, b.count);
  }
  var solidOnes = buffers.filter(function (b) { return b.alpha >= 0.999; });
  var seeThrough = buffers.filter(function (b) { return b.alpha < 0.999; });
  gl.disable(gl.BLEND); gl.depthMask(true); gl.depthFunc(gl.LESS);
  solidOnes.forEach(paint);
  if (seeThrough.length) {
    // Depth pre-pass, then blend only the nearest surface layer: atoms show through the
    // isosurface, but a lobe behind another one is not painted over it.
    gl.colorMask(false, false, false, false); seeThrough.forEach(paint);
    gl.colorMask(true, true, true, true); gl.depthMask(false); gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    seeThrough.forEach(paint);
    gl.disable(gl.BLEND); gl.depthMask(true); gl.depthFunc(gl.LESS);
  }
}

/* ---------- 2D fallback (no WebGL): depth-sorted discs and sticks ---------- */
function shade(c, k) { return "rgb(" + Math.round(255 * Math.min(1, c[0] * k)) + "," + Math.round(255 * Math.min(1, c[1] * k)) + "," + Math.round(255 * Math.min(1, c[2] * k)) + ")"; }
function draw2D(F) {
  var items = [];
  atoms.forEach(function (a) { var v = toView(a.p, F); items.push({ z: v[2], kind: 0, v: v, a: a }); });
  bonds.forEach(function (b) {
    var A = atoms[b[0]], B = atoms[b[1]], m = mul(add(A.p, B.p), 0.5);
    [[A, m], [B, m]].forEach(function (h) { var v1 = toView(h[0].p, F), v2 = toView(h[1], F); items.push({ z: (v1[2] + v2[2]) / 2 - 0.01, kind: 1, v1: v1, v2: v2, c: h[0].c }); });
  });
  arrows.forEach(function (a) { var v1 = toView(a.s, F), v2 = toView(a.e, F); items.push({ z: Math.max(v1[2], v2[2]), kind: 2, v1: v1, v2: v2, a: a }); });
  items.sort(function (x, y) { return x.z - y.z; });
  items.forEach(function (it) {
    if (it.kind === 0) {
      var s = toScreen(it.v, F); if (!s) return;
      var rr = it.a.r * s.s, g = o2.createRadialGradient(s.x - 0.35 * rr, s.y - 0.35 * rr, 0.1 * rr, s.x, s.y, rr);
      g.addColorStop(0, shade(it.a.c, 1.35)); g.addColorStop(0.6, shade(it.a.c, 0.95)); g.addColorStop(1, shade(it.a.c, 0.55));
      o2.fillStyle = g; o2.beginPath(); o2.arc(s.x, s.y, rr, 0, 2 * Math.PI); o2.fill();
    } else {
      var s1 = toScreen(it.v1, F), s2 = toScreen(it.v2, F); if (!s1 || !s2) return;
      var col = it.kind === 1 ? shade(it.c, 0.9) : shade(it.a.c, 1);
      o2.strokeStyle = col; o2.lineCap = "round"; o2.lineWidth = Math.max(1, 2 * (it.kind === 1 ? bondR : it.a.r) * (s1.s + s2.s) / 2);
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
function draw() {
  pending = false;
  var F = frame(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  var w = Math.round(F.W * dpr), h = Math.round(F.H * dpr);
  if (ov.width !== w || ov.height !== h) { ov.width = w; ov.height = h; }
  o2.setTransform(dpr, 0, 0, dpr, 0, 0); o2.clearRect(0, 0, F.W, F.H);
  if (gl) drawGL(F); else draw2D(F);
  if (!gl && D.grid) {
    o2.fillStyle = dark ? "rgba(250,250,250,0.8)" : "rgba(49,51,63,0.8)"; o2.font = "13px sans-serif";
    o2.fillText("Isosurfaces need WebGL, which this browser does not provide.", 12, 22);
  }
  labels.forEach(function (l) {
    var s = toScreen(toView(l.pos, F), F); if (!s) return;
    o2.font = "600 " + l.size + "px system-ui, -apple-system, 'Segoe UI', sans-serif";
    o2.lineWidth = 3; o2.lineJoin = "round"; o2.strokeStyle = dark ? "rgba(0,0,0,0.55)" : "rgba(255,255,255,0.85)";
    o2.textAlign = "center"; o2.textBaseline = "middle";
    o2.strokeText(l.text, s.x, s.y); o2.fillStyle = l.color; o2.fillText(l.text, s.x, s.y);
  });
}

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
function release(e) {
  if (!pointers[e.pointerId]) return;
  delete pointers[e.pointerId]; wrap.style.cursor = "grab";
  if (e.pointerType === "touch" && moved < 8 && count() === 0) {
    var now = Date.now();
    if (now - lastTap < 320) { reset(); lastTap = 0; } else lastTap = now;
  }
}
wrap.addEventListener("pointerup", release);
wrap.addEventListener("pointercancel", release);
wrap.addEventListener("dblclick", reset);
wrap.addEventListener("contextmenu", function (e) { e.preventDefault(); });
wrap.addEventListener("wheel", function (e) {
  // Only Ctrl/Cmd+wheel (also what a trackpad pinch sends) zooms; a plain wheel keeps scrolling the page.
  if (!(e.ctrlKey || e.metaKey)) { flashHint(); return; }
  e.preventDefault(); zoomBy(Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.01))); request();
}, { passive: false });
var gestureScale = 1;  // Safari's trackpad pinch
wrap.addEventListener("gesturestart", function (e) { e.preventDefault(); gestureScale = 1; });
wrap.addEventListener("gesturechange", function (e) {
  e.preventDefault(); if (count() >= 2) return;  // a touch pinch is handled by the pointer events
  zoomBy(e.scale / gestureScale); gestureScale = e.scale; request();
});
if (window.ResizeObserver) new ResizeObserver(request).observe(wrap); else window.addEventListener("resize", request);

reset();
updateTheme();
setInterval(updateTheme, 1000);
})();
</script></body></html>
"""
