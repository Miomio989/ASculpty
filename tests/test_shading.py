"""Crease-aware shading normals, the rounded box primitive, and exporter/renderer agreement (0.11.0)."""
import numpy as np

from asculpty import cli, prims, shading


def _fn(m):
    return shading.face_normals_and_angles(m.positions.astype(np.float64), m.faces)[0]


def test_box_keeps_hard_edges_cylinder_splits_cap():
    b = prims.box((1, 1, 1))
    assert np.allclose(shading.corner_normals(b.positions, b.faces, 45), _fn(b)[:, None, :], atol=1e-5)   # welded cube: every corner = its face
    c = prims.cylinder(0.5, 1, 48)
    cn, fn = shading.corner_normals(c.positions, c.faces, 45), _fn(c)
    cap = np.abs(fn[:, 1]) > 0.99
    assert np.allclose(cn[cap], fn[cap][:, None, :], atol=1e-5)               # caps are flat, not blended into the wall
    wall = ~cap
    assert np.abs(cn[wall][:, :, 1]).max() < 1e-4                             # wall normals stay horizontal (smooth around, crisp at the rim)
    ang = np.degrees(np.arccos(np.clip((cn[wall][:, 0] * cn[wall][:, 1]).sum(1), -1, 1)))
    assert ang.max() < 10                                                     # ... and vary smoothly between neighbours


def test_smooth_surfaces_stay_smooth_and_modes_behave():
    s = prims.sphere((0.5, 0.5, 0.5), 20)
    p = s.positions.astype(np.float64)
    radial = p / np.linalg.norm(p, axis=1, keepdims=True)
    assert np.abs(shading.corner_normals(p, s.faces, 45) - radial[s.faces]).max() < 0.02
    flat = shading.corner_normals(p, s.faces, 0)
    assert np.allclose(flat, _fn(s)[:, None, :], atol=1e-5)                   # crease 0 = flat shading
    full = shading.corner_normals(prims.box((1, 1, 1)).positions, prims.box((1, 1, 1)).faces, 180)
    assert np.allclose(np.linalg.norm(full, axis=-1), 1, atol=1e-4)           # crease 180 = fully smooth, still unit length


def test_corner_normals_handle_degenerate_and_empty_input():
    assert shading.corner_normals(np.zeros((0, 3)), np.zeros((0, 3), int)).shape == (0, 3, 3)
    P = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])
    out = shading.corner_normals(P, np.array([[0, 1, 2]]), 45)               # zero-area triangle must not produce NaN
    assert np.isfinite(out).all()


def test_rounded_box_is_watertight_outward_and_exact_size():
    m = prims.rbox((1.0, 0.6, 0.4), 0.08, 2)
    assert np.allclose(m.positions.min(0), [-0.5, -0.3, -0.2], atol=1e-6) and np.allclose(m.positions.max(0), [0.5, 0.3, 0.2], atol=1e-6)
    e = np.sort(np.concatenate([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]]), axis=1)
    assert set(np.unique(e, axis=0, return_counts=True)[1].tolist()) == {2}   # closed 2-manifold
    P = m.positions.astype(np.float64)
    vol = np.einsum("ij,ij->i", P[m.faces[:, 0]], np.cross(P[m.faces[:, 1]], P[m.faces[:, 2]])).sum() / 6
    assert 0.20 < vol < 0.24                                                   # positive (outward) and slightly under the sharp box 0.24
    # the bevel is a true arc: every vertex of the corner zone lies at distance `r` from the inner box
    inner = np.array([0.5, 0.3, 0.2]) - 0.08
    d = np.linalg.norm(P - np.clip(P, -inner, inner), axis=1)
    assert np.allclose(d, 0.08, atol=1e-5)


def test_rounded_box_radius_is_clamped_and_command_works(tmp_path, monkeypatch, capsys):
    assert len(prims.rbox((1, 0.02, 1), 0.5, 1).faces) > 0                    # radius larger than the thin side is clamped, not an error
    monkeypatch.setenv("ASCULPTY_SESSION", str(tmp_path / ".s"))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["session", "-c", "new mode=cgi"]) == 0
    assert cli.main(["session", "-c", "box name=b size=1,0.5,0.5 round=0.05 rseg=2 ; check b"]) == 0
    out = capsys.readouterr().out
    assert "b: " in out and "FAIL" not in out


def _glb_vertex_count(path):
    import json
    import struct
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + n])
    prim = doc["meshes"][0]["primitives"][0]
    return doc["accessors"][prim["attributes"]["NORMAL"]]["count"]


def test_exporter_splits_normals_at_creases(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCULPTY_SESSION", str(tmp_path / ".s"))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["session", "-c", "new mode=cgi ; box name=b size=1,1,1 ; sphere name=s r=0.5 seg=8 ; export b.glb b ; export s.glb s"]) == 0
    assert _glb_vertex_count(tmp_path / "b.glb") == 24                        # a hard-edged cube exports 4 verts per face, like a DCC tool would
    s_verts = _glb_vertex_count(tmp_path / "s.glb")
    assert s_verts == len(prims.sphere((0.5, 0.5, 0.5), 8).positions)        # a smooth sphere is not split


def test_blob_build_is_chunk_invariant():
    """Memory-bounded blob evaluation (x-slabs + running arg-min) must give exactly the unchunked surface and region tags."""
    from asculpty import blob
    nodes = [{"t": "ell", "c": [0, 0, 0], "r": [0.2, 0.1, 0.15], "k": 0.02, "tag": "a", "op": "add"},
             {"t": "capsule", "a": [0.1, 0, 0], "b": [0.3, 0.2, 0], "ra": 0.05, "rb": 0.03, "k": 0.02, "tag": "b", "op": "add"},
             {"t": "sphere", "c": [0, 0.1, 0], "r": 0.04, "k": 0.0, "tag": "c", "op": "sub"}]
    big, slots1, _ = blob.build(nodes, 0.012, "x", chunk=10_000_000)
    small, slots2, _ = blob.build(nodes, 0.012, "x", chunk=700)
    assert slots1 == slots2 and np.array_equal(big.faces, small.faces) and np.allclose(big.positions, small.positions)
    assert np.array_equal(big.material_ids, small.material_ids) and set(big.material_ids.tolist()) == {0, 1}
