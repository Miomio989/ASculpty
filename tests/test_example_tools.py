"""Regression tests for the tools added while remaking the examples (0.7.0): lock, face, skirt arc / multi-fit, eye + view options."""
import numpy as np
import pytest

from asculpty import cli, garment
from asculpty.project import Project


@pytest.fixture
def session(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASCULPTY_SESSION", str(tmp_path / ".s"))
    monkeypatch.chdir(tmp_path)

    def run(script):
        code = cli.main(["session", "-c", script])
        return code, capsys.readouterr().out

    run.dir = tmp_path / ".s"
    return run


def test_lock_builds_one_tapered_shell(session):
    assert session("new mode=cgi")[0] == 0
    code, out = session('blob new h ; lock h pts="0,0,0 0.02,0.1,0 0.05,0.2,0.01 0.06,0.3,0.02" r=0.02,0.015,0.004 seg=8 sym=x k=0.006 ; '
                        "blob mesh h cell=0.006 name=h")
    assert code == 0, out
    assert "lock -> blob h: +8 capsules" in out
    assert "shells=1" in out, out                                            # the mirrored pair fuses at the root: one watertight blob, no glued parts


def test_lock_rejects_bad_input(session):
    assert session("new mode=cgi")[0] == 0
    assert session('lock nope pts="0,0,0 0,1,0" r=0.01')[0] == 1                    # unknown blob
    assert session("blob new h")[0] == 0
    assert session('lock h pts="0,0,0" r=0.01')[0] == 1                             # needs two points
    assert session('lock h pts="0,0,0 0,0,0" r=0.01')[0] == 1                       # degenerate


def test_lock_radii_taper_along_the_path(session):
    from asculpty.cmds_hair import _spline
    p = _spline(np.array([[0, 0, 0], [0, 1, 0], [0.3, 2, 0]], float), 10)
    assert p.shape == (11, 3) and np.allclose(p[0], 0) and np.allclose(p[-1], [0.3, 2, 0], atol=1e-9)
    assert np.all(np.diff(p[:, 1]) > 0)                                             # monotone along a monotone input: no overshoot loops


def test_face_needs_generated_landmarks_and_places_strokes(session):
    assert session("new mode=realtime")[0] == 0
    assert session("sphere name=s r=0.1 ; face s")[0] == 1                          # not a gen-human body: clear error, no guessing
    code, out = session("gen human name=b style=anime sex=f height=1.5 fingers=0 cell=0.02 tris=6000 skin=0 ; face b")
    assert code == 0, out
    info = session("info")[1]
    for part in ("face_lash", "face_lower", "face_brow", "face_nose", "face_mouth", "face_blush0"):
        assert part in info, part


def test_face_strokes_sit_on_the_eye_landmarks(session):
    """The lid line must hug the eyeball: its centroid lies within 1.6 eye radii of the eye centre (the old hand-placed coordinates missed it)."""
    assert session("new mode=realtime")[0] == 0
    assert session("gen human name=b style=anime sex=f height=1.5 fingers=0 cell=0.02 tris=6000 skin=0 ; face b")[0] == 0
    proj = Project.open(str(session.dir))
    fc = proj.scene.blobs["b"]["face"]
    P = proj.scene.objs["face_lash"].mesh.positions
    right = P[P[:, 0] > 0]
    c = right.mean(0)
    assert abs(c[0] - fc["ex"]) < 1.6 * fc["er"] and abs(c[1] - fc["ey"]) < 1.6 * fc["er"]


def test_skirt_open_arc_is_a_clean_open_wrap():
    m = garment.skirt(1.0, 0.5, (0.12, 0.10), (0.3, 0.28), seg=48, rings=8, arc=(165, 375))
    assert len(m.faces) == 8 * 47 * 2                                                 # no wrap-around seam face strip
    edges = np.sort(np.concatenate((m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]])), axis=1)
    _, cnt = np.unique(edges, axis=0, return_counts=True)
    assert (cnt == 1).sum() > 0                                                       # open at the back
    ang = np.degrees(np.arctan2(m.positions[:, 2], m.positions[:, 0])) % 360
    assert not np.any((ang > 20) & (ang < 160))                                       # the back half (z>0) stays empty
    full = garment.skirt(1.0, 0.5, (0.12, 0.10), (0.3, 0.28), seg=48, rings=8)
    assert len(full.faces) == 8 * 48 * 2


def test_apron_over_dress_stays_outside_it():
    """The 0.6.x apron was fitted to the body only, so the dress folds poked through it. Fitting to the dress as well keeps it clear."""
    dress = garment.skirt(1.0, 0.4, (0.125, 0.108), (0.235, 0.215), seg=120, rings=20, folds=12, amp=0.035)
    apron = garment.skirt(1.0, 0.5, (0.135, 0.118), (0.225, 0.205), seg=120, rings=20, fit_points=dress.positions.astype(float), pad=0.012,
                          arc=(165, 375))
    for y in (0.9, 0.7, 0.55):
        d = dress.positions[np.abs(dress.positions[:, 1] - y) < 0.012]
        a = apron.positions[np.abs(apron.positions[:, 1] - y) < 0.012]
        th = np.arctan2(a[:, 2], a[:, 0])
        for t, r in zip(th[::5], np.hypot(a[::5, 0], a[::5, 2]), strict=False):
            near = d[np.abs(np.arctan2(d[:, 2], d[:, 0]) - t) < 0.06]
            if len(near):
                assert r >= np.hypot(near[:, 0], near[:, 2]).max() + 0.006, (y, t)


def test_anime_eyes_are_mostly_iris(session):
    """The 0.6 anime eye was a small iris inside a wide white ring (doll-like); now the iris fills the visible dome."""
    assert session("new mode=cgi")[0] == 0
    assert session("gen human name=b style=anime sex=f height=1.5 fingers=0 cell=0.02 tris=8000 skin=0")[0] == 0
    proj = Project.open(str(session.dir))
    eyes = proj.scene.objs["b_eyes"]
    ids = np.asarray(eyes.mesh.material_ids)
    names = eyes.slots
    white = (ids == names.index("eye_white")).sum()
    colored = np.isin(ids, [names.index(n) for n in ("iris", "pupil", "iris_rim", "eye_hi")]).sum()
    assert colored / (colored + white) > 0.25                                       # old 43 deg iris covered ~13% of the ball, the new 66 deg one ~30%
