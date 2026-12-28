"""Solid-geometry invariants for the procedural terrain builders (CPU only)."""

import unittest

import numpy as np

from grail.pipelines import gen_terrain


def _triangles(faces):
    """Fan-triangulate quads; triangles pass through unchanged."""
    return np.asarray([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])


def _signed_volume(verts, tris):
    tri = verts[tris]
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def _outward(verts, tris):
    """Per triangle: does the winding normal point away from the convex piece's centroid?"""
    tri = verts[tris]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.einsum("ij,ij->i", normals, tri.mean(axis=1) - verts.mean(axis=0)) > 0


class TerrainSolidTest(unittest.TestCase):
    def test_wedge_matches_analytic_prism(self):
        for h0, h1 in [(0.1, 0.3), (0.3, 0.1), (0.2, 0.2)]:
            verts, tris = gen_terrain._wedge_mesh(0.4, 1.0, 1.5, h0, h1)
            verts, tris = np.asarray(verts), np.asarray(tris)
            self.assertTrue(_outward(verts, tris).all(), f"inward faces for h0={h0}, h1={h1}")
            self.assertAlmostEqual(_signed_volume(verts, tris), 1.0 * 1.5 * (h0 + h1) / 2.0)

    def test_generated_pieces_are_outward_wound(self):
        generators = {
            "curb": gen_terrain.generate_curb_pieces,
            "slope": gen_terrain.generate_slope_pieces,
            "stairs": gen_terrain.generate_stair_pieces,
        }
        for name, generate in generators.items():
            for seed in range(5):
                for verts, faces, _color, _is_quad in generate(seed):
                    verts, tris = np.asarray(verts), _triangles(faces)
                    with self.subTest(terrain=name, seed=seed):
                        self.assertTrue(_outward(verts, tris).all())
                        self.assertGreater(_signed_volume(verts, tris), 0.0)


if __name__ == "__main__":
    unittest.main()
