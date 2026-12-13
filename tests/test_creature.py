import numpy as np
import pytest

from asculpty import blob as blobmod
from asculpty import cli, creature, refine, tools
from asculpty.errors import SculptError


@pytest.fixture
def session(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASCULPTY_SESSION", str(tmp_path / ".s"))
    monkeypatch.chdir(tmp_path)

    def run(script):
        code = cli.main(["session", "-c", script])
        return code, capsys.readouterr().out

    run.dir = tmp_path
    return run


RIBS = [[[0, 0, 0], [0.4, 0.4, 0]], [[0, 0, 0], [0.6, 0.1, 0.05]], [[0, 0, 0], [0.5, -0.4, 0]]]


def _closed(mesh):
    E = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
    directed = {tuple(e) for e in E.tolist()}
    return len(directed) == len(E) and all((b, a) in directed for a, b in directed)      # every edge used once per direction


def test_membrane_is_one_closed_oriented_sheet():
    m = creature.membrane_mesh(RIBS, rows=10, cols=5, thick=0.004)
    assert _closed(m)
    assert tools.shells(m)[0] == 1
    P = m.positions.astype(float)
    vol = np.einsum("ij,ij->i", P[m.faces[:, 0]], np.cross(P[m.faces[:, 1]], P[m.faces[:, 2]])).sum() / 6
    assert vol > 0                                                       # outward winding
    assert (m.areas > 1e-9).all()                                        # no degenerate triangles at the root


def test_membrane_billow_bulges_toward_direction_and_scallop_cuts_edge():
    flat = creature.membrane_mesh(RIBS, billow=0.0, scallop=0.0)
    bulged = creature.membrane_mesh(RIBS, billow=0.08, scallop=0.3, toward=(0, 0, 1))
    assert bulged.positions[:, 2].max() > flat.positions[:, 2].max() + 0.015
    assert bulged.areas.sum() < flat.areas.sum() * 1.2
    assert creature.membrane_mesh(RIBS, billow=0.0, scallop=0.3).areas.sum() < flat.areas.sum()


def test_membrane_rejects_bad_ribs():
    with pytest.raises(SculptError):
        creature.membrane_mesh([[[0, 0, 0], [1, 0, 0]]])
    with pytest.raises(SculptError):
        creature.resample([[0, 0, 0], [0, 0, 0]])


def test_scale_height_is_bounded_and_deterministic():
    rng = np.random.default_rng(0)
    P = rng.random((4000, 3)) * 0.3
    N = np.tile([0.0, 0.0, 1.0], (4000, 1))
    h1, e1 = creature.scale_height(P, N, 0.05, seed=3)
    h2, _ = creature.scale_height(P, N, 0.05, seed=3)
    h3, _ = creature.scale_height(P, N, 0.05, seed=4)
    assert np.array_equal(h1, h2) and not np.array_equal(h1, h3)
    assert 0 <= h1.min() and h1.max() <= 1.0 and 0 <= e1.min() and e1.max() <= 1.0
    assert h1.std() > 0.1                                                # a real pattern, not a constant


def test_refine_snaps_new_vertices_onto_exact_surface():
    nodes = [{"t": "sphere", "c": [0, 0, 0], "r": 0.3, "k": 0.0, "tag": "a"}, {"t": "sphere", "c": [0.2, 0, 0], "r": 0.2, "k": 0.05, "tag": "b"}]
    cell = 0.04
    mesh, slots, _ = blobmod.build(nodes, cell, "t")
    fine, slots2 = refine.refine(nodes, mesh, cell, 1)
    assert len(fine.faces) == 4 * len(mesh.faces) and slots == slots2
    f = refine.sdf_at(blobmod.expand(nodes), fine.positions, 2 * cell)
    g = refine.sdf_at(blobmod.expand(nodes), mesh.positions, 2 * cell)
    assert np.abs(f).max() < 0.2 * np.abs(g).max()                  # grid mesh is off the surface by sub-cell amounts, refined mesh is on it
    assert tools.shells(fine)[0] == 1 and _closed(fine)


def test_session_creature_commands(session):
    session("new mode=cgi")
    code, out = session("blob new b ; blob add b ell c=0,0.5,0 r=0.25,0.4,0.2 k=0.05 tag=torso ; blob mesh b cell=0.03 refine=1 name=body ; "
                        "scales body slot=torso size=0.06 depth=0.01 groove=dark ; "
                        'membrane name=w ribs="0.3,0.5,0 0.9,0.9,0 | 0.3,0.5,0 1.0,0.5,0.05 | 0.3,0.5,0 0.8,0.1,0" sym=x ; check w')
    assert code == 0, out
    assert "closed membrane" in out and "w_r" in out and "scales body" in out
    code, out = session("scales nothere")
    assert code != 0
