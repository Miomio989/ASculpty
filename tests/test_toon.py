import numpy as np
import pytest
from PIL import Image

from asculpty import cli, render


@pytest.fixture
def session(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASCULPTY_SESSION", str(tmp_path / ".s"))
    monkeypatch.chdir(tmp_path)

    def run(script):
        code = cli.main(["session", "-c", script])
        return code, capsys.readouterr().out

    run.dir = tmp_path
    return run


SCENE = ("sphere name=ball r=0.4 seg=24 at=0,0.4,0 mat=red color=#d04040 ; box name=crate size=0.5,0.5,0.5 at=0.5,0.25,-0.3 mat=blue color=#4060d0")


def test_toon_view_writes_jpeg_with_ink(session):
    assert session("new mode=cgi")[0] == 0
    code, out = session(SCENE + " ; view front mode=toon size=300 out=toon.jpg bg=#ffffff")
    assert code == 0, out
    img = Image.open(session.dir / "toon.jpg")
    assert img.format == "JPEG" and img.height == 300
    px = np.asarray(img.convert("L"), float)
    assert (px < 60).sum() > 80                      # ink lines exist and are dark
    assert (px > 245).sum() > px.size * 0.2          # background is the requested white


def test_ink_zero_removes_outlines_and_thin_lines_stay_thin(session):
    session("new mode=cgi")
    session(SCENE)
    session("view front mode=toon size=300 ink=0 out=a.png bg=#ffffff")
    session("view front mode=toon size=300 ink=1 out=b.png bg=#ffffff")
    a = np.asarray(Image.open(session.dir / "a.png").convert("L"), float)
    b = np.asarray(Image.open(session.dir / "b.png").convert("L"), float)
    added = int((b < 90).sum() - (a < 90).sum())      # pixels that only exist because of the ink pass
    assert 0 < added < b.size * 0.06                  # outlines are very thin: a few percent of the frame at most


def test_gradient_material_varies_with_height(session):
    session("new mode=cgi")
    session("box name=col size=0.3,1.0,0.3 at=0,0.5,0 mat=g color=#ff0000 ; mat g grad=#0000ff gloss=0")
    code, out = session("view front mode=toon size=300 ink=0 out=g.png bg=#ffffff")
    assert code == 0, out
    im = np.asarray(Image.open(session.dir / "g.png").convert("RGB"), float)
    ys, xs = np.nonzero(im.max(-1) - im.min(-1) > 60)          # saturated pixels = the object, not the grey background
    cx = int(np.median(xs))
    top, bot = im[ys.min() + 15, cx], im[ys.max() - 15, cx]
    assert top[0] > top[2] and bot[2] > bot[0]       # red on top, blue at the bottom


def test_shade_has_discrete_bands():
    nv = np.zeros((1, 64, 3), np.float32)
    ang = np.linspace(-1.4, 1.4, 64)
    nv[0, :, 0], nv[0, :, 2] = np.sin(ang), np.cos(ang)
    from asculpty import toon
    base = np.tile(np.array([0.8, 0.5, 0.4], np.float32), (1, 64, 1))
    out = toon.shade(base, base, np.zeros((1, 64)), np.tile(np.array([0, 1.0], np.float32), (1, 64, 1)), np.zeros((1, 64)), np.zeros((1, 64)), nv)
    lum = out.mean(-1)[0]
    assert len(np.unique(np.round(lum, 2))) < 24 and lum.max() > lum.min() * 1.2
    assert "toon" in render.MODES


def test_drop_bowties_splits_pinch_points():
    from asculpty import tools
    from asculpty.mesh import Mesh
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    m = Mesh(P, np.array([[0, 1, 2], [0, 3, 4]]))
    keep, dropped = tools.drop_bowties(m, np.ones(2, bool))
    assert dropped == 2 and not keep.any()
    ok, dropped = tools.drop_bowties(Mesh(P, np.array([[0, 1, 2], [0, 2, 3]])), np.ones(2, bool))
    assert dropped == 0 and ok.all()


def test_smooth_border_only_moves_border_vertices():
    from asculpty import tools
    from asculpty.mesh import Mesh
    ang = np.linspace(0, 2 * np.pi, 13)[:-1]
    rad = np.where(np.arange(12) % 2 == 0, 1.0, 1.3)               # saw-tooth border
    P = np.vstack([[0, 0, 0], np.stack((rad * np.cos(ang), rad * np.sin(ang), 0 * ang), 1)])
    F = np.array([[0, 1 + i, 1 + (i + 1) % 12] for i in range(12)])
    m = tools.smooth_border(Mesh(P, F), 10)
    r2 = np.linalg.norm(m.positions[1:, :2], axis=1)
    assert np.allclose(m.positions[0], 0) and np.ptp(r2) < 0.1 * np.ptp(rad)


def test_select_and_mat_assign_smooth_and_torus_aliases(session):
    session("new mode=cgi")
    code, out = session("sphere name=s r=0.5 seg=16 ; select s where=\"y>0\" name=sel smooth=2 ; mat assign cap s sel=@ smooth=2 ; torus name=t major=0.4 minor=0.1 ; info t")
    assert code == 0, out
    assert "size=1x0.19" in out                          # R= and r= collide (keys ignore case); major=/minor= do not


def test_export_ignores_toon_only_material_keys(session):
    session("new mode=cgi")
    code, out = session("box name=b mat=m color=#ff0000 ; mat m grad=#0000ff shine=1 gloss=0.5 ; export out.glb force=1")
    assert code == 0, out
    assert (session.dir / "out.glb").stat().st_size > 200


def test_examples_manifest_matches_files():
    """The examples system: manifest must list exactly the scripts/JPEGs on disk, one multi-view JPG per example."""
    import json
    from pathlib import Path

    from PIL import Image
    root = Path(__file__).resolve().parent.parent / "examples"
    man = json.loads((root / "manifest.json").read_text())
    assert man["iteration"] and man["policy"]
    listed = {e["id"] for e in man["examples"]}
    assert listed, "manifest lists no examples"
    for e in man["examples"]:
        assert (root / e["script"]).exists(), e["script"]
        img = root / e["image"]
        assert img.exists() and img.suffix == ".jpg", e["image"]
        im = Image.open(img)
        assert im.width > im.height                                  # several views laid out side by side
    on_disk = {p.stem for p in root.glob("*.asc")}
    assert on_disk == listed, (on_disk, listed)                      # no orphan scripts


def _run_example(session, capsys, tmp_path, name, new_cmd, subs=()):
    """Run an example script without its final `view` line (keeps the committed JPG untouched) and return `check` output.
    `subs` swaps expensive resolution settings for coarse ones so CI stays fast and small (the geometry recipe is unchanged)."""
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "examples" / f"{name}.asc").read_text()
    for old, new in subs:
        assert old in text, old
        text = text.replace(old, new)
    script = tmp_path / f"{name}.asc"
    script.write_text("\n".join(ln for ln in text.splitlines() if not ln.startswith("view ") and not ln.startswith("check")))
    assert session(new_cmd)[0] == 0
    assert cli.main(["session", "run", str(script)]) == 0, capsys.readouterr().out[-600:]
    capsys.readouterr()


def test_chest_example_realtime_budget(session, capsys, tmp_path):
    _run_example(session, capsys, tmp_path, "chest", "new mode=realtime tier=oblivion")
    code, out = session("check open=1")
    assert "[FAIL]" not in out, out
    assert "[PASS] scene budget (realtime)" in out                    # <= 8000 tris, Oblivion class
    info = session("info detail=1")[1]
    assert all(n in info for n in ("plank0", "plank2", "lid", "lock", "ring_l", "ring_r"))
    assert session("info")[1].count("skin=yes") == 0                  # static prop


def test_teapot_example_is_one_fused_pot_plus_lid(session, capsys, tmp_path):
    _run_example(session, capsys, tmp_path, "teapot", "new mode=cgi",
                 subs=[("cell=0.0017", "cell=0.004"), ("tris=150000", "tris=30000")])
    code, out = session("check")
    assert "[FAIL]" not in out, out
    assert "shells=1" in session("info pot")[1]                       # belly, spout, handle, foot, collar = ONE watertight surface
    assert "lid" in session("list")[1]                                # the lid is deliberately a separate object
    assert "gold" in session("mat list")[1]


def test_mushrooms_example_regions(session, capsys, tmp_path):
    _run_example(session, capsys, tmp_path, "mushrooms", "new mode=cgi",
                 subs=[("cell=0.0021", "cell=0.005"), ("tris=200000", "tris=40000")])
    code, out = session("check")
    assert "[FAIL]" not in out, out
    info = session("info m")[1]
    assert "shells=1" in info                                         # three mushrooms + moss + stones fused into one surface
    assert all(r in info for r in ("moss", "cap", "stem", "gill"))    # region materials survive meshing and the exact gill cuts


def test_demon_character_example(session, capsys, tmp_path):
    _run_example(session, capsys, tmp_path, "demon", "new mode=cgi",
                 subs=[("cell=0.0105 refine=1", "cell=0.025 refine=0"), ("cell=0.0088", "cell=0.012")])
    code, out = session("check")
    assert "[FAIL]" not in out, out
    names = session("list")[1]
    assert all(n in names for n in ("demon", "wing_l", "wing_r", "ring"))
    assert "shells=1" in session("info demon")[1]                      # body, head, horns, claws, hooves, tail: ONE watertight surface
    assert "shells=2" in session("info wing_r")[1]                     # bone skeleton + membrane sheet
    for slot in ("horn", "pupil", "belly", "skin_head"):               # regions + exact cuts survived meshing, scales and QEM
        assert session(f"select demon slot={slot}")[0] == 0, slot


def test_fast_rasterizer_matches_reference_loop():
    import numpy as np

    from asculpty import raster
    rng = np.random.default_rng(5)
    P = rng.uniform(0, 200, (240, 3))
    F = np.arange(240).reshape(-1, 3)
    P[:, 2] = rng.uniform(1, 9, 240)
    tid, bar, zb = raster.rasterize(P[:, 0], P[:, 1], P[:, 2], F, 200, 200)
    ref_z = np.full((200, 200), np.inf, np.float32)                    # brute-force depth reference
    for f in F:
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = P[f]
        a = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(a) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(200) + 0.5, np.arange(200) + 0.5)
        w0 = ((x1 - xs) * (y2 - ys) - (x2 - xs) * (y1 - ys)) / a
        w1 = ((x2 - xs) * (y0 - ys) - (x0 - xs) * (y2 - ys)) / a
        w2 = 1 - w0 - w1
        d = (w0 * z0 + w1 * z1 + w2 * z2).astype(np.float32)
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (d < ref_z)
        ref_z[m] = d[m]
    assert np.array_equal(np.isfinite(zb), np.isfinite(ref_z))
    fin = np.isfinite(ref_z)
    assert np.allclose(zb[fin], ref_z[fin], atol=1e-4)
    assert (tid[fin] >= 0).all()


def test_pbr_view_with_floor_and_free_camera(session):
    assert session("new mode=cgi")[0] == 0
    code, out = session("sphere name=s r=0.4 at=0,0.4,0 mat=m color=#cc3322 ; mat m rough=0.3 ; "
                        "view az200el20 mode=pbr floor=1 size=160 persp=24 out=p.png")
    assert code == 0, out
    from PIL import Image
    im = Image.open(session.dir / "p.png")
    assert im.size[0] > 100 and im.getextrema()[0][1] > 100            # lit image, not blank
    assert session("view az999x mode=pbr out=q.png")[0] == 1           # malformed camera is an error with a hint


def test_cut_skirt_stroke_commands(session):
    assert session("new mode=cgi")[0] == 0
    code, out = session("plane name=p size=1 seg=10 ; cut p where=\"x-0.013\" keep=pos mat=a ; "
                        "sphere name=s r=0.5 seg=24 ; stroke name=st on=s pts=\"-0.2,0 0.2,0\" r=0.01 mat=ink ; "
                        "skirt name=sk y0=1 y1=0.5 top=0.1,0.1 hem=0.3,0.3 mat=cloth ; mat ink soft=0.7")
    assert code == 0, out
    assert "cut p:" in out and "stroke st:" in out and "skirt sk:" in out
    assert session("cut s where=\"y-10\"")[0] == 1                    # a cut that misses the object is an error, not a silent no-op


def test_soft_normals_blend_toward_smooth():
    import numpy as np

    from asculpty import render
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.8]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]])
    vn = render._vertex_normals(P, F)
    ns = render._soft_normals(P, F, vn, iters=20)
    assert np.allclose(np.linalg.norm(ns, axis=1), 1.0, atol=1e-5)
    assert np.linalg.norm(ns[0] - ns[3]) < np.linalg.norm(vn[0] - vn[3]) + 1e-6   # diffusion never sharpens


def test_downward_skin_shadow_stays_warm_not_purple():
    """Hands/fingers point down: the 2nd cel band must not turn skin into a saturated purple (the 0.6.0 'purple mitten' bug)."""
    import numpy as np

    from asculpty import toon
    skin = np.array([0.99, 0.89, 0.83], np.float32)
    nv = np.array([0.0, -1.0, 0.0], np.float32)[None, None]       # a downward-facing palm
    out = toon.shade(skin[None, None], skin[None, None], np.array([[0.8]]), np.array([[[0.0, 1.0]]]),
                     np.array([[0.0]]), np.array([[0.0]]), nv)[0, 0]
    assert out[0] > 0.60 and out[0] > out[2] + 0.02               # readable warm shadow, red leads blue


def test_hard_specular_is_tinted_gloss_not_a_white_hole():
    import numpy as np

    from asculpty import toon
    boot = np.array([0.20, 0.20, 0.25], np.float32)
    nv = toon.HALF.astype(np.float32)[None, None]                 # normal aligned with the half vector -> peak highlight
    out = toon.shade(boot[None, None], boot[None, None], np.array([[0.5]]), np.array([[[0.0, 1.0]]]),
                     np.array([[0.9]]), np.array([[0.0]]), nv)[0, 0]
    assert out.max() < 0.80                                       # gloss reads as painted sheen, not a near-white dot
    assert out.max() > boot.max()                                 # ...but still a highlight


def test_radial_gradient_centre_vs_rim():
    import numpy as np

    from asculpty import toon
    top = np.array([1.0, 0.5, 0.0], np.float32)
    bot = np.array([0.2, 0.0, 0.0], np.float32)
    nv = np.array([0.0, 0.0, 1.0], np.float32)[None, None]
    gc = np.zeros((1, 1, 3), np.float32)
    gr = np.ones((1, 1), np.float32)
    gm = np.ones((1, 1), np.float32)
    centre = np.zeros((1, 1, 3), np.float32)
    rim = np.array([1.0, 0.0, 0.0], np.float32)[None, None]
    kw = dict(gloss=np.zeros((1, 1)), shine=np.zeros((1, 1)), gmode=gm, gc=gc, gr=gr)
    c0 = toon.shade(top[None, None], bot[None, None], np.array([[0.5]]), np.array([[[0.0, 1.0]]]), nv=nv, wp=centre, **kw)[0, 0]
    c1 = toon.shade(top[None, None], bot[None, None], np.array([[0.5]]), np.array([[[0.0, 1.0]]]), nv=nv, wp=rim, **kw)[0, 0]
    assert c0[0] > c1[0] + 0.2                          # centre keeps the bright top colour, rim fades to the bottom colour


def test_sheet_views_and_inset(session, tmp_path):
    out = tmp_path / "sheet.jpg"
    assert session("new mode=cgi")[0] == 0
    code, msg = session(f"sphere name=s r=0.5 seg=20 mat=skin ; mat skin color=#ff8800 grad=#7a2a00 gradmode=radial ; "
                        f"view sheet mode=toon views=front,3q,left inset=0,0,0 fr=0.6 size=200 ss=2 out={out}")
    assert code == 0, msg
    assert out.exists() and out.stat().st_size > 1000
    from PIL import Image
    im = Image.open(out)
    assert im.width > im.height                         # 3 full panels + 1 inset laid out horizontally
