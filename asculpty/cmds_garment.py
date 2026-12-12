"""Commands: exact cuts (`cut`) and parametric cloth (`skirt`)."""
import numpy as np

from . import garment, tools
from .args import fail
from .ctx import parse_color
from .expr import compile_expr
from .session import command


def _paint(ctx, o, ids, mask, mat):
    ctx.material(mat)
    k = ctx.slot(o, mat)
    o.slot_mat[mat] = mat
    ids[mask] = k


@command("cut")
def cmd_cut(ctx, a):
    """cut [OBJ] where="expr" [keep=both|pos|neg mat=POSMAT negmat=NEGMAT]: split triangles exactly along expr==0 (expr is NUMERIC here,
    e.g. where="y-1.03"; vars x y z nx ny nz). Edges then lie on the curve; paint / delete either side with no jagged borders."""
    o = ctx.obj(a)
    expr = a.str("where")
    if not expr:
        fail('cut [obj] where="y-1.03" [keep=both|pos|neg mat= negmat=]   (numeric expression: the cut runs where it is 0)')
    keep = a.enum("keep", ("both", "pos", "neg"), "both")
    pm, nm = a.str("mat"), a.str("negmat")
    fn = compile_expr(expr, ["x", "y", "z", "nx", "ny", "nz"], numeric=True)
    m = o.mesh
    P = m.positions.astype(np.float64)
    N = m.vertex_normals().astype(np.float64)
    f = fn(x=P[:, 0], y=P[:, 1], z=P[:, 2], nx=N[:, 0], ny=N[:, 1], nz=N[:, 2])
    if not (f > 0).any() or not (f < 0).any():
        fail(f"cut: '{expr}' does not cross '{o.name}' (range {f.min():.3f}..{f.max():.3f})")
    before = len(m.faces)
    ids0 = ctx.face_slots(o)
    new, side = garment.iso_split(m.replace(material_ids=ids0), f)
    ids = new.material_ids.copy()
    if pm:
        _paint(ctx, o, ids, side, pm)
    if nm:
        _paint(ctx, o, ids, ~side, nm)
    new = new.replace(material_ids=ids)
    removed = 0
    if keep != "both":
        drop = np.flatnonzero(~side if keep == "pos" else side)
        removed = len(drop)
        new = tools.delete_faces(new, drop)
        new = tools.compact(new)
    ctx.set_mesh(o, new)
    ctx.say(f"cut {o.name}: {before} -> {len(new.faces)} tris along {expr}=0" + (f"; removed {removed}" if removed else ""))


def _two(a, key, default):
    v = a.vec(key, 2, default)
    return v


@command("skirt")
def cmd_skirt(ctx, a):
    """skirt name= y0= y1= top=rx,rz hem=rx,rz [at=cx,cz curve=1 folds=N amp=0.05 scallops=N scamp=0.02 fit=OBJ[,OBJ] fitslots=a,b pad=0.008 arc=a0,a1 (degrees, front=270: an open wrap such as an apron)
    seg=192 rings=30 thick=0.003 mat= color=]: a flared cloth ring (waist y0 -> hem y1), pushed outside the fitted body hull."""
    name = a.str("name", "skirt")
    y0, y1 = a.num("y0"), a.num("y1")
    if y0 is None or y1 is None or y1 >= y0:
        fail("skirt needs y0=<waist height> y1=<hem height> with y1 < y0")
    top, hem = _two(a, "top", None), _two(a, "hem", None)
    if top is None or hem is None:
        fail("skirt needs top=rx,rz and hem=rx,rz (ellipse radii in metres)")
    centre = a.vec("at", 2, [0.0, 0.0])
    pts = None
    fits = a.list("fit", None)
    if fits:
        parts = []
        sl = a.list("fitslots", None)
        for fit in fits:
            if fit not in ctx.scene.objs:
                fail(f"skirt fit: no object '{fit}'")
            fo = ctx.scene.objs[fit]
            p = fo.mesh.positions.astype(np.float64)
            use = [fo.slots.index(s) for s in (sl or []) if s in fo.slots]
            if use:                                                # fitslots only narrow objects that actually have those slots (a skirt worn over the body is used whole)
                ok = np.isin(ctx.face_slots(fo), use)
                p = fo.mesh.positions[np.unique(fo.mesh.faces[ok])].astype(np.float64)
            parts.append(p)
        pts = np.concatenate(parts)
    m = garment.skirt(y0, y1, top, hem, centre, seg=a.int("seg", 192), rings=a.int("rings", 30), curve=a.num("curve", 1.0),
                      folds=a.int("folds", 0), amp=a.num("amp", 0.0), fold_pow=a.num("foldpow", 1.2), phase=a.num("phase", 0.0),
                      scallops=a.int("scallops", 0), sc_amp=a.num("scamp", 0.0), fit_points=pts, pad=a.num("pad", 0.008), name=name, arc=a.vec("arc", 2, None))
    th = a.num("thick", 0.003)
    if th > 0:
        m = tools.solidify(m, th, -1.0)
    matn, col = a.str("mat", "cloth"), a.str("color")
    if col or matn not in ctx.scene.mats:
        ctx.material(matn, color=parse_color(col) if col else None)
    ctx.add(name, m, [matn], {matn: matn}, activate=False, replace=a.bool("replace", False))
    ctx.say(f"skirt {name}: {len(m.faces)} tris, waist y={y0}, hem y={y1}")


def _front_z(tree, P, N, xy, snap, front):
    """Surface height under (x, y) seen from the front (-Z) or back: median of the outermost vertices inside the snap radius."""
    for rad in (snap, snap * 2, snap * 4, snap * 8):
        idx = tree.query_ball_point(xy, rad)
        if idx:
            idx = np.asarray(idx)
            z = P[idx, 2]
            ext = z.min() if front else z.max()
            sel = idx[np.abs(z - ext) < 0.004]
            return float(P[sel, 2].mean()), N[sel].mean(axis=0)
    fail(f"stroke: nothing under x={xy[0]:.3f}, y={xy[1]:.3f} (check coordinates, or pass on=OBJ,OBJ)")


@command("stroke")
def cmd_stroke(ctx, a):
    """stroke name= on=OBJ[,OBJ] pts="x,y x,y ..." r=0.0015[,..] [lift=0.001 side=front|back sym=x sides=6 snap=0.003 mat= color=]
    Painted line / lash / brow / mouth / lacing: a thin tube laid on the surface seen from the front (-Z): you give 2D points, the
    height comes from the surface (optionally mirrored across x=0). Radii taper along the stroke."""
    from scipy.spatial import cKDTree

    from . import prims
    from .mesh import Mesh
    name, raw = a.str("name", "stroke"), a.str("pts")
    on = a.list("on", None)
    if not raw or not on:
        fail('stroke name= on=OBJ[,OBJ] pts="x,y x,y ..." r=0.0015[,0.002,..] [lift=0.001 side=front|back sym=x mat= color=]')
    for n in on:
        if n not in ctx.scene.objs:
            fail(f"stroke: no object '{n}'")
    P = np.concatenate([ctx.scene.objs[n].mesh.positions.astype(np.float64) for n in on])
    N = np.concatenate([ctx.scene.objs[n].mesh.vertex_normals().astype(np.float64) for n in on])
    tree = cKDTree(P[:, :2])
    pts = np.array([[float(v) for v in t.split(",")] for t in raw.split()])
    if pts.shape[1] != 2 or len(pts) < 2:
        fail("stroke pts need >= 2 points as x,y")
    from scipy.interpolate import CubicSpline
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, d[-1], 28)
    dense = CubicSpline(d, pts, bc_type="natural")(t) if len(pts) > 2 else pts[0] + (pts[1] - pts[0]) * np.linspace(0, 1, 28)[:, None]
    front, snap, lift = a.enum("side", ("front", "back"), "front") == "front", a.num("snap", 0.003), a.num("lift", 0.001)
    hits = [_front_z(tree, P, N, p, snap, front) for p in dense]
    z = np.array([h[0] for h in hits])
    for _ in range(3):                                          # smooth the height profile along the stroke (vertex spacing noise)
        z = np.r_[z[0], (z[:-2] + 2 * z[1:-1] + z[2:]) / 4, z[-1]]
    nrm = np.array([h[1] / max(np.linalg.norm(h[1]), 1e-9) for h in hits])
    path = np.column_stack((dense, z)) + nrm * lift
    radii = a.vec("r", 0, [0.0015], False)
    sides = a.int("sides", 6)
    mesh = prims.tube(path, radii, sides, 40, True)
    if a.str("sym") == "x":
        mirror = Mesh(mesh.positions * [-1, 1, 1], mesh.faces[:, ::-1], name=name)
        mesh = mesh.merged(mirror)
    matn, col = a.str("mat", "stroke"), a.str("color")
    if col or matn not in ctx.scene.mats:
        ctx.material(matn, color=parse_color(col) if col else None)
    ctx.add(name, mesh.replace(material_ids=None), [matn], {matn: matn}, activate=False, replace=a.bool("replace", False))
    ctx.say(f"stroke {name}: {len(mesh.faces)} tris on {','.join(on)}")
