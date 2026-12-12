"""Regression tests for the adult humanoid anatomy and the close-up `view focus=` tool."""
import numpy as np
import pytest
from PIL import Image

from asculpty import blob, cli, humanoid, tools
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


def _section(mesh, y, side):
    """Exact horizontal cross-section points (triangle edges x plane y=const) of one leg/arm; side -1 = character's left (-X)."""
    P, F = mesh.positions.astype(float), mesh.faces
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = P[F[:, i]], P[F[:, j]]
        hit = (a[:, 1] - y) * (b[:, 1] - y) < 0
        t = (y - a[hit, 1]) / (b[hit, 1] - a[hit, 1])
        pts.append(a[hit] + (b[hit] - a[hit]) * t[:, None])
    pts = np.concatenate(pts)
    return pts[pts[:, 0] * side > 0.02]


def test_adult_has_readable_volume_detail_budget_and_one_shell(session):
    code, out = session("new mode=realtime tier=psp name=t ; gen human name=hero style=real sex=m")
    assert code == 0, out
    scene = Project.open(session.dir).scene
    body = scene.objs["hero"].mesh
    skel = scene.skeleton()
    assert audit(body, None, skel)["ok"] and tools.shells(body)[0] == 1
    assert len(body.faces) + len(scene.objs["hero_eyes"].mesh.faces) <= scene.budget["triangles"]
    P = body.positions.astype(float)
    # limbs must read as volumes, not sticks (README principle 7): minimum cross-section extents at standard heights
    thigh = _section(body, 0.72, -1)
    calf = _section(body, 0.36, -1)
    assert np.ptp(thigh[:, 0]) > 0.115 and np.ptp(thigh[:, 2]) > 0.14, "thigh too thin"
    assert np.ptp(calf[:, 0]) > 0.080 and np.ptp(calf[:, 2]) > 0.095, "calf too thin"
    # ears must protrude past the cranium (they were invisible before): head is widest at ear height
    eye_y = scene.rig["positions"][scene.rig["names"].index("eye.L")][1]
    ear_w = np.ptp(P[(np.abs(P[:, 1] - (eye_y - 0.01)) < 0.012) & (P[:, 1] > 1.2)][:, 0])
    crown_w = np.ptp(P[(np.abs(P[:, 1] - (eye_y + 0.09)) < 0.012) & (P[:, 1] > 1.2)][:, 0])
    assert ear_w > crown_w + 0.02, (ear_w, crown_w)
    # the face + hands keep a real share of the triangle budget instead of being decimated like the thighs
    ids = body.material_ids
    slots = scene.objs["hero"].slots
    detail = np.isin(ids, [i for i, n in enumerate(slots) if n == "head" or n.startswith(("hand_", "thumb_"))]).sum()
    assert detail / len(body.faces) > 0.20, detail / len(body.faces)


def test_facedetail_zero_falls_back_to_uniform_decimation(session):
    code, out = session("new mode=realtime tier=ps2 name=t ; gen human name=kid style=chibi cell=0.02 tris=2600 fingers=0 facedetail=0")
    assert code == 0, out
    assert len(Project.open(session.dir).scene.objs["kid"].mesh.faces) <= 2600


def test_all_styles_and_sexes_build_symmetric_single_shells(session):
    for style, sex in (("anime", "f"), ("chibi", "n")):
        code, out = session(f"new mode=realtime tier=psp name=t force=1 ; gen human name=h style={style} sex={sex} cell=0.016")
        assert code == 0, (style, out)
        body = Project.open(session.dir).scene.objs["h"].mesh
        assert tools.shells(body)[0] == 1
        P = body.positions
        assert abs(P[:, 0].min() + P[:, 0].max()) < 0.02                  # left/right symmetric around x=0


def test_humanoid_table_is_symmetric_and_feet_on_the_ground():
    ch = humanoid.human(1.75, "real", "m", 0.5, False, "apose")
    names = ch["names"]
    pos = np.array(ch["positions"])
    for a in names:
        if a.endswith(".L"):
            L, R = pos[names.index(a)], pos[names.index(a[:-2] + ".R")]
            assert np.allclose(L * [-1, 1, 1], R, atol=1e-9), a
    toe_y = pos[names.index("toe.L")][1]
    assert 0.0 < toe_y < 0.06


def test_view_focus_fills_the_frame_and_rejects_bad_targets(session, tmp_path):
    session("new mode=realtime tier=ps2 name=t ; gen human name=kid style=chibi cell=0.02 tris=2600 fingers=0")

    def coverage(path):
        im = np.asarray(Image.open(path).convert("RGB")).astype(int)
        bg = im[:, 2:3]                                                   # the backdrop is a vertical gradient: compare per row
        return float((np.abs(im - bg).sum(axis=2) > 60).mean())

    far, near = tmp_path / "far.png", tmp_path / "near.png"
    assert session(f"view front size=200 out={far}")[0] == 0
    assert session(f"view front focus=head size=200 out={near}")[0] == 0
    assert coverage(near) > coverage(far) * 1.4                          # the close-up is dominated by the head
    assert session(f"view sheet focus=hand size=120 out={tmp_path / 's.png'}")[0] == 0
    assert session(f"view front focus=0,0.5,0 fr=0.3 size=120 out={tmp_path / 'p.png'}")[0] == 0
    code, out = session("view front focus=hed")
    assert code == 1 and "did you mean head" in out


def test_default_cell_adapts_so_wide_poses_and_fingers_never_exceed_the_grid_limit():
    for style, sex, pose in (("real", "m", "apose"), ("real", "f", "tpose"), ("anime", "f", "tpose"), ("chibi", "n", "apose")):
        ch = humanoid.face_minus_z(humanoid.human({"real": 1.75, "anime": 1.65, "chibi": 1.0}[style], style, sex, 0.9, True, pose))
        wish = {"real": 1.75, "anime": 1.65, "chibi": 1.0}[style] / 285          # the cgi+fingers default that used to raise TOO_FINE
        cell = blob.fit_cell(ch["nodes"], wish)
        assert cell >= wish
        kmax = max(n.get("k", 0) for n in blob.expand(ch["nodes"]))
        lo, hi = blob.bounds_of(ch["nodes"], kmax + 4 * cell)
        assert int(np.ceil((hi - lo).max() / cell)) <= 320


def test_pointed_ears_reach_past_round(session):
    assert session("new mode=cgi ; gen human name=a style=anime sex=f ears=round skin=0")[0] == 0
    pa = Project.open(session.dir).scene.objs["a"].mesh.positions
    assert session("gen human name=b style=anime sex=f ears=pointed skin=0")[0] == 0
    pb = Project.open(session.dir).scene.objs["b"].mesh.positions
    ha, hb = pa[pa[:, 1] > 1.45], pb[pb[:, 1] > 1.45]      # head region only (hands are far below)
    assert hb[:, 0].max() > ha[:, 0].max() + 0.01          # the elf tip sweeps further out than the round ear
    assert tools.shells(Project.open(session.dir).scene.objs["b"].mesh)[0] == 1   # still one watertight body


def test_blob_ellipsoid_rotation(session):
    assert session("new mode=cgi ; blob new b ; blob add b ell c=0,0,0 r=0.3,0.1,0.1 rot=0,0,45 ; blob mesh b cell=0.04 name=o")[0] == 0
    p = Project.open(session.dir).scene.objs["o"].mesh.positions
    ex, ey = np.ptp(p[:, 0]), np.ptp(p[:, 1])
    assert ey > 0.25 and abs(ex - ey) < 0.12               # 45 deg about Z equalises x/y extents (unrotated x~0.6, y~0.2)
