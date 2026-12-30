import base64
import json
import re
import unittest

import numpy as np
from ase import Atoms

import mol_viewer

WATER_XYZ = """3
Water
O 0.000000 0.000000 0.117790
H 0.000000 0.755453 -0.471161
H 0.000000 -0.755453 -0.471161
"""


def payload(html):
    data = re.search(r"var EMBEDDED = (\{.*?\});\n", html, re.S).group(1)
    return json.loads(data.replace("<\\/", "</"))


def synthetic_cube(units_sign=1):
    """A p_z-like function on a small grid around one oxygen atom (Bohr unless units_sign < 0)."""
    n, step = 9, 0.5
    origin = -step * (n - 1) / 2
    lines = ["test cube", "p_z", f"    1 {origin:.6f} {origin:.6f} {origin:.6f}"]
    for axis in range(3):
        vector = [0.0, 0.0, 0.0]
        vector[axis] = step
        lines.append(f"{units_sign * n:5d} {vector[0]:.6f} {vector[1]:.6f} {vector[2]:.6f}")
    lines.append("    8 8.000000 0.000000 0.000000 0.000000")
    grid = origin + step * np.arange(n)
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    values = (z * np.exp(-(x * x + y * y + z * z))).ravel()
    for start in range(0, values.size, 6):
        lines.append(" ".join(f"{v:.5e}" for v in values[start:start + 6]))
    return "\n".join(lines) + "\n", values


class MolViewerTest(unittest.TestCase):
    def test_water_atoms_bonds_and_colours(self):
        data = payload(mol_viewer.xyz_html(WATER_XYZ))
        self.assertEqual(len(data["atoms"]["pos"]), 9)
        self.assertEqual(sorted(map(tuple, data["atoms"]["bonds"])), [(0, 1), (0, 2)])
        self.assertEqual(data["atoms"]["color"][1], "#ffffff")
        rotation = np.array(data["rotation"]).reshape(3, 3)
        self.assertTrue(np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-8))
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)

    def test_chips_on_atoms_and_groups_of_layers(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        label = {"pos": atoms.positions[1], "text": "+0.10", "atom": 1, "chip": True, "color": "#2f6db3"}
        layers = mol_viewer.scene_payload(atoms, layers=[{"id": "charges", "group": "numbers", "labels": [label]},
                                                         {"id": "dipole", "labels": [{"pos": [0, 0, 1], "text": "μ"}]}])["layers"]
        self.assertEqual(layers[0]["group"], "numbers")
        self.assertEqual(layers[0]["labels"], [{"pos": [0.0, 0.0, 0.74], "text": "+0.10", "color": "#2f6db3", "size": 15, "chip": True, "atom": 1}])
        self.assertNotIn("group", layers[1])
        self.assertEqual(set(layers[1]["labels"][0]), {"pos", "text", "color", "size"})

    def test_page_is_self_contained(self):
        html = mol_viewer.xyz_html(WATER_XYZ)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("<script src", html)
        self.assertNotIn(mol_viewer.PAYLOAD_MARKER, html)

    def test_arrows_and_labels(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        html = mol_viewer.atoms_html(atoms, arrows=[{"start": np.zeros(3), "end": np.array([0, 0, 1.0])}],
                                     labels=[{"pos": np.array([0, 0, 1.3]), "text": "</script>"}])
        self.assertEqual(html.count("</script>"), 1)  # a label cannot close the script tag
        layer = payload(html)["layers"][0]
        self.assertEqual(layer["arrows"][0]["end"], [0.0, 0.0, 1.0])
        self.assertEqual(layer["labels"][0]["text"], "</script>")

    def test_cube_grid_is_converted_from_bohr(self):
        for sign, scale in [(1, mol_viewer.BOHR_TO_ANGSTROM), (-1, 1.0)]:
            text, values = synthetic_cube(sign)
            data = payload(mol_viewer.cube_html(text, isovalue=0.05, opacity=0.8, signed=True))
            grid = data["grids"][0]
            self.assertEqual(grid["dims"], [9, 9, 9])
            self.assertAlmostEqual(grid["axes"][2][2], 0.5 * scale, places=5)
            decoded = np.frombuffer(base64.b64decode(grid["data"]), dtype="<f4")
            self.assertTrue(np.allclose(decoded, values, rtol=1e-4, atol=1e-6))
            self.assertTrue(grid["signed"])
            self.assertEqual(data["active"], 0)
            self.assertAlmostEqual(data["opacity"], 0.8)

    def test_density_cube_has_one_surface(self):
        text, _ = synthetic_cube()
        data = payload(mol_viewer.cube_html(text, isovalue=0.05, signed=False))
        self.assertEqual(len(data["grids"]), 1)
        self.assertFalse(data["grids"][0]["signed"])

    def test_scene_combines_layers_and_surfaces(self):
        text, _ = synthetic_cube()
        atoms = Atoms("O", positions=[[0, 0, 0]])
        data = payload(mol_viewer.scene_html(
            atoms, toolbar=True, focus="mo-0",
            layers=[{"id": "forces", "label": "Forces", "arrows": [{"start": [0, 0, 0], "end": [1, 0, 0]}]},
                    {"id": "dipole", "label": "Dipole", "arrows": [], "visible": False}],
            surfaces=[{"name": "MO 0", "cube_text": text, "signed": True},
                      {"name": "Density", "cube_text": text, "signed": False}],
            active_surface=1))
        self.assertEqual([layer["id"] for layer in data["layers"]], ["forces", "dipole"])
        self.assertFalse(data["layers"][1]["visible"])
        self.assertEqual([grid["name"] for grid in data["grids"]], ["MO 0", "Density"])
        self.assertEqual(data["active"], 1)
        self.assertTrue(data["toolbar"])
        self.assertEqual(len(data["key"]), 16)  # remembers the view for this structure
        self.assertEqual(data["focus"], "mo-0")
        self.assertEqual(data["atoms"]["sym"], ["O"])

    def test_trajectory_frames_and_per_frame_layers(self):
        start = Atoms("H2O", positions=[[0.0, 0.8, -0.5], [0.0, -0.8, -0.5], [0.0, 0.0, 0.1]])
        final = Atoms("H2O", positions=[[0.0, 0.76, -0.47], [0.0, -0.76, -0.47], [0.0, 0.0, 0.12]])
        frames = [{"positions": start.positions, "label": "start"}, {"positions": final.positions, "label": "optimized"}]
        per_frame = [{"arrows": [{"start": [0, 0, 0], "end": [0, 0, 1]}]}, {"arrows": []}]
        data = payload(mol_viewer.scene_html(final, toolbar=True, frames=frames,
                                             layers=[{"id": "forces", "label": "Forces", "frames": per_frame}]))
        self.assertEqual(len(data["frames"]), 2)
        self.assertEqual(data["home"], 1)
        self.assertEqual(data["frame"], 1)
        self.assertEqual(data["frames"][0]["label"], "start")
        self.assertEqual(sorted(map(tuple, data["frames"][0]["bonds"])), [(0, 2), (1, 2)])
        self.assertEqual(len(data["layers"][0]["frames"]), 2)
        self.assertEqual(data["layers"][0]["frames"][0]["arrows"][0]["end"], [0.0, 0.0, 1.0])
        self.assertFalse(data["editable"])  # an embedded page cannot hand edits back
        with self.assertRaises(ValueError):
            mol_viewer.scene_payload(final, frames=[{"positions": [[0, 0, 0]]}, {"positions": [[0, 0, 1]]}])

    def test_editable_payload_lists_elements(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        data = mol_viewer.scene_payload(atoms, toolbar=True, editable=True, atom_colors=["#112233", "#445566"])
        self.assertTrue(data["editable"])
        self.assertEqual(data["elements"]["O"][0], "#ff0d0d")
        self.assertIn("Xe", data["elements"])
        self.assertEqual(data["atoms"]["color"], ["#112233", "#445566"])
        self.assertEqual(len(data["atoms"]["cov"]), 2)
        self.assertNotIn("frames", data)


if __name__ == "__main__":
    unittest.main()
