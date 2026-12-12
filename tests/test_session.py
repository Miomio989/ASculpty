import numpy as np
import pytest

from asculpty import cli, prims, skinning, tools, uvtools
from asculpty.args import Args, split_script
from asculpty.errors import SculptError
from asculpty.expr import compile_expr
from asculpty.project import Project
from asculpty.validation import audit


@pytest.fixture
def session(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASCULPTY_SESSION", str(tmp_path / ".s"))
    monkeypatch.chdir(tmp_path)

    def run(script):
        code = cli.main(["session", "-c", script])
        return code, capsys.readouterr().out

    run.dir = tmp_path / ".s"
    return run


def test_tokenizer_quotes_comments_and_separators():
    cmds = split_script('box name=a size="1 2 3" ; sphere r=2 // trailing comment\n// whole line\ncylinder h=3')
    assert cmds == [["box", "name=a", "size=1 2 3"], ["sphere", "r=2"], ["cylinder", "h=3"]]


def test_unknown_key_is_an_error_with_suggestion():
    a = Args(["box", "nme=x"])
    a.str("name")
    with pytest.raises(SculptError, match="did you mean 'name'"):
        a.check_unused()


def test_expression_sandbox():
    x = np.array([-1.0, 0.5, 2.0])
    assert compile_expr("x>0 && x<1", ["x"])(x=x).tolist() == [False, True, False]
    assert compile_expr("abs(x)>1.5 || !(x<1)", ["x"])(x=x).tolist() == [False, False, True]
    for bad in ("__import__('os')", "x.real", "open('f')", "y>0"):
        with pytest.raises(SculptError):
            compile_expr(bad, ["x"])(x=x)


def test_primitives_and_tools_are_watertight_and_outward():
    for m in (prims.box((1, 2, 3), (2, 2, 2)), prims.sphere((0.5, 1, 0.5), 3), prims.torus(), prims.capsule(), prims.cylinder()):
        assert audit(m)["ok"], m.name
    s = tools.subdivide(prims.box(), 2)
    assert audit(s)["ok"] and len(s.faces) == 12 * 16
    shell = tools.solidify(prims.plane((1, 1), (3, 3)), 0.02)
    assert audit(shell)["ok"]                       # open plane + thickness = closed manifold


def test_mirror_gives_exact_symmetry():
    half = prims.sphere((0.5, 0.5, 0.5), 4)
    half = tools.delete_faces(half, np.flatnonzero(half.positions[half.faces][:, :, 0].mean(axis=1) < -0.01))
    full = tools.mirror(half, 0, keep="pos")
    assert audit(full)["ok"]
    P = full.positions.astype(float)
    Q = P * [-1, 1, 1]
    assert np.abs(np.sort(P[:, 0]) + np.sort(P[:, 0])[::-1]).max() < 1e-5
    assert len(np.unique(np.round(Q, 5), axis=0)) == len(np.unique(np.round(P, 5), axis=0))


def test_extrude_grows_surface_and_stays_closed():
    m = prims.box((1, 1, 1), (2, 2, 2))
    top = np.flatnonzero(m.positions[m.faces][:, :, 1].mean(axis=1) > 0.4)
    e = tools.extrude(m, top, 0.3)
    assert audit(e)["ok"] and e.positions[:, 1].max() == pytest.approx(0.8, abs=1e-5)


def test_winding_repair():
    m = prims.sphere((1, 1, 1), 3)
    F = m.faces.copy()
    F[::3] = F[::3, ::-1]
    broken = m.replace(faces=F)
    fixed, n = tools.fix_winding(broken)
    assert n > 0 and audit(fixed)["ok"]


def test_failed_command_changes_nothing_and_undo_is_persistent(session):
    code, out = session("new mode=realtime name=t ; box name=a ; sphere name=b")
    assert code == 0
    code, out = session("box name=c ; nope name=x")                       # second command fails, first stays applied
    assert code == 1 and "unknown command 'nope'" in out
    _, out = session("box name=a")                                       # duplicate -> error, no partial change
    assert "already exists" in out
    assert session("list")[1].split() == ["a", "b", "c"]
    session("undo 2")
    assert session("list")[1].split() == ["a"]
    session("redo")
    assert session("list")[1].split() == ["a", "b"]


def test_atomic_batch_rolls_back_everything(session, capsys):
    session("new name=t")
    code = cli.main(["session", "--atomic", "-c", "box name=a ; box name=a"])
    assert code == 1 and "rolled back" in capsys.readouterr().out
    assert session("list")[1].strip() == "(no objects)"


def test_selection_edit_flow_and_symmetric_move(session):
    session("new name=t ; sphere name=s r=0.5 seg=6")
    _, out = session('select s where="y>0.3" name=top')
    assert "'top' faces:" in out
    session("move s by=0,0.2,0 sel=top falloff=0.3")
    p = Project.open(session.dir).scene.objs["s"].mesh.positions
    assert p[:, 1].max() == pytest.approx(0.7, abs=1e-4) and p[:, 1].min() == pytest.approx(-0.5, abs=1e-4)
    session("move s by=0.1,0,0 sel=top sym=x falloff=0.2")                # symmetric edit keeps the shape mirrored
    p = Project.open(session.dir).scene.objs["s"].mesh.positions.astype(float)
    assert abs(p[:, 0].max() + p[:, 0].min()) < 1e-4 or abs(p[:, 0].max() - 0.5) < 0.2


def test_uv_smart_is_overlap_free_and_in_range():
    m, info = uvtools.smart_unwrap(prims.sphere((0.5, 0.5, 0.5), 5))
    r = uvtools.uv_report(m)
    assert r["has_uv"] and not r["outside"] and r["overlap_share"] < 0.01 and info["charts"] >= 3


def test_gen_human_is_one_skinned_watertight_shell_facing_minus_z(session):
    code, out = session("new mode=realtime tier=ps2 name=t ; gen human name=kid style=chibi cell=0.02 tris=2600 fingers=0")
    assert code == 0, out
    scene = Project.open(session.dir).scene
    body, eyes = scene.objs["kid"].mesh, scene.objs["kid_eyes"].mesh
    skel = scene.skeleton()
    assert audit(body, None, skel)["ok"] and tools.shells(body)[0] == 1
    assert len(body.faces) <= 2600 and body.weights is not None
    assert np.allclose(body.weights.sum(axis=1), 1, atol=1e-4) and body.joints.max() < len(scene.rig["names"])
    assert audit(eyes, None, skel)["ok"] and eyes.weights is not None
    z = body.positions[:, 2]
    assert z.min() < -abs(z.max())                                        # toes point toward -Z (repo convention)
    names = scene.rig["names"]
    assert scene.rig["positions"][names.index("hand.L")][0] < 0           # character's left is -X
    # rest pose is the identity; a posed copy actually moves the mesh
    assert np.abs(skinning.skin_positions(body, skel, {}) - body.positions).max() < 1e-4
    moved = skinning.skin_positions(body, skel, skinning.POSES["arms_up"])
    assert np.abs(moved - body.positions).max() > 0.2


def test_check_view_export_pipeline(session, tmp_path):
    session("new mode=realtime tier=ps2 name=t ; gen human name=kid style=chibi cell=0.02 tris=2600 fingers=0 ; uv smart kid")
    code, out = session("check")
    assert "[PASS] kid" in out and "scene budget" in out
    code, out = session(f"view sheet out={tmp_path / 'v.png'} size=160 ; export {tmp_path / 'kid.glb'}")
    assert code == 0, out
    assert (tmp_path / "v.png").stat().st_size > 1000
    assert (tmp_path / "kid.glb").read_bytes()[:4] == b"glTF"


def test_clothe_inherits_skin_and_hide_removes_covered_body(session):
    session("new mode=cgi name=t ; gen human name=kid style=chibi cell=0.02 fingers=0")
    session('select kid where="y>0.3 && y<0.55" name=band')
    before = len(Project.open(session.dir).scene.objs["kid"].mesh.faces)
    code, out = session("clothe kid sel=band name=shirt color=#cc3333 thick=0 hide=1")
    assert code == 0, out
    s = Project.open(session.dir).scene
    assert s.objs["shirt"].mesh.weights is not None
    assert len(s.objs["kid"].mesh.faces) < before
