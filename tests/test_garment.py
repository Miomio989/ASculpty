"""Garment tools: exact iso-curve cuts, fitted skirts, strokes, soft toon normals."""
import numpy as np
import pytest

from asculpty import garment
from asculpty.errors import SculptError
from asculpty.mesh import Mesh


def _grid(n=9, size=1.0):
    xs = np.linspace(-size / 2, size / 2, n)
    P = np.array([[x, y, 0.0] for y in xs for x in xs])
    F = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            F += [[a, b, c], [a, c, d]]
    return Mesh(P, np.array(F), name="grid")


def _area(m):
    P = m.positions.astype(np.float64)
    f = m.faces
    return 0.5 * np.linalg.norm(np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]), axis=1)


def test_iso_split_is_exact_and_conserves_area():
    g = _grid()
    f = g.positions[:, 0] - 0.0137                     # a plane that cuts through triangle interiors
    out, side = garment.iso_split(g, f)
    assert abs(_area(out).sum() - _area(g).sum()) < 1e-9
    assert (_area(out) > 0).all()
    on_cut = np.isclose(out.positions[:, 0], 0.0137, atol=1e-6)
    assert on_cut.sum() >= 8
    # every face lies strictly on one side of the curve: exact border, no triangle-aligned zig-zag
    cx = out.positions[out.faces][..., 0]
    assert (cx[side].min(axis=1) >= 0.0137 - 1e-6).all() and (cx[~side].max(axis=1) <= 0.0137 + 1e-6).all()
    assert abs(_area(out)[side].sum() - (0.5 - 0.0137)) < 1e-9


def test_iso_split_keeps_winding_and_materials():
    g = _grid(5)
    g = g.replace(material_ids=np.arange(len(g.faces)) % 2)
    out, _ = garment.iso_split(g, g.positions[:, 1] + 0.1)
    assert (out.face_normals[:, 2] > 0).all()
    assert set(np.unique(out.material_ids)) == {0, 1}


def test_skirt_is_outside_body_hull_and_outward():
    body = np.array([[0.2 * np.cos(t), y, 0.15 * np.sin(t)] for y in np.linspace(0.6, 1.0, 9) for t in np.linspace(0, 6.28, 40)])
    m = garment.skirt(1.0, 0.6, (0.05, 0.05), (0.3, 0.3), seg=64, rings=10, fit_points=body, pad=0.01)
    assert len(m.faces) == 64 * 10 * 2
    r = np.hypot(m.positions[:, 0] / 0.2, m.positions[:, 2] / 0.15)
    top = m.positions[:, 1] > 0.95
    assert r[top].min() >= 1.0                          # the waist ring was pushed out of the body
    c = m.positions[m.faces].mean(axis=1)
    assert (np.einsum("ij,ij->i", m.face_normals, c * [1, 0, 1]) > 0).all()


def test_skirt_rejects_bad_args():
    with pytest.raises(SculptError):
        garment.skirt(1.0, 0.5, (0.1, 0.1), (0.2, 0.2), seg=4)
