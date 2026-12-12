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
