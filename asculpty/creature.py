"""Creature building blocks: membranes stretched between rib curves (bat/dragon wings, capes, fins) and a shingled scale hide.

Both are pure geometry (numpy): `membrane_mesh` returns ONE closed, watertight, slightly thick sheet; `scale_height` returns a per-vertex
displacement height for a jittered-lattice Voronoi pattern whose plates overlap along a flow direction.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .errors import SculptError
from .mesh import Mesh


def resample(pts, n=192):
    """Smooth curve through `pts`, returned as n points evenly spaced by arc length."""
    p = np.asarray(pts, np.float64)
    if len(p) < 2:
        raise SculptError("BAD_RIB", "a rib needs at least two points")
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] < 1e-9:
        raise SculptError("BAD_RIB", "rib points coincide")
    if len(p) == 2:
        t = np.linspace(0, 1, n)[:, None]
        return p[0] + (p[1] - p[0]) * t
    sp = CubicSpline(d, p, bc_type="natural")
    tt = np.linspace(0, d[-1], 1024)
    c = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(sp(tt), axis=0), axis=1))]
    return sp(np.interp(np.linspace(0, c[-1], n), c, tt))


def _at(curve, u):
    """Point of a resampled curve at fraction u (array) in [0, 1]."""
    x = np.clip(u, 0, 1) * (len(curve) - 1)
    i = np.minimum(x.astype(int), len(curve) - 2)
    f = (x - i)[..., None]
    return curve[i] * (1 - f) + curve[i + 1] * f


def membrane_mesh(ribs, rows=16, cols=7, scallop=0.22, lead=0.0, billow=0.05, toward=(0, 0, 1), thick=0.004, u0=0.05, name="membrane"):
    """Closed thin sheet between consecutive rib curves.

    ribs     list of point lists; all ribs start at (about) the same root (the wrist). Panel p lies between rib p and p+1.
    scallop  depth (fraction of rib length) of the concave trailing edge between two neighbouring ribs (panels 1..); `lead` for panel 0.
    billow   how far (m) the free middle of each panel bulges toward the `toward` direction (membranes are held tight at the bones).
    thick    sheet thickness (m); the sheet is closed with a rim so the mesh is watertight.
    Returns (Mesh, rib_ids per vertex) where the mesh has one material slot.
    """
    if len(ribs) < 2:
        raise SculptError("BAD_RIB", "membrane needs at least two ribs")
    R = [resample(r) for r in ribs]
    cols_f, cols_p = [], []
    for p in range(len(R) - 1):
        f = np.linspace(0, 1, cols + 1)
        f = f if p == 0 else f[1:]
        cols_f.append(f)
        cols_p.append(np.full(len(f), p))
    f, pan = np.concatenate(cols_f), np.concatenate(cols_p)
    s = np.linspace(0, 1, rows)[:, None]
    cut = np.where(pan == 0, lead, scallop) * np.sin(np.pi * f) ** 0.85
    u = u0 + (1 - cut[None, :] - u0) * s                                   # (rows, ncol) fraction along both ribs
    base = np.empty((rows, len(f), 3))
    for j in range(len(f)):
        a, b = R[pan[j]], R[pan[j] + 1]
        base[:, j] = (1 - f[j]) * _at(a, u[:, j]) + f[j] * _at(b, u[:, j])
    du = np.gradient(base, axis=0)
    dv = np.gradient(base, axis=1)
    n = np.cross(du, dv)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    ref = np.asarray(toward, float)
    if (n @ ref).sum() < 0:
        n = -n
    shape = np.sin(np.pi * f)[None, :] ** 0.9 * (s ** 0.6) * (1 - 0.35 * s)
    amp = np.where(pan == 0, 0.45, 1.0)[None, :] * billow
    mid = base + n * (amp * shape)[..., None]
    n2 = np.cross(np.gradient(mid, axis=0), np.gradient(mid, axis=1))
    n2 /= np.maximum(np.linalg.norm(n2, axis=-1, keepdims=True), 1e-12)
    n2 = np.where(((n2 * n).sum(-1) < 0)[..., None], -n2, n2)
    top, bot = mid + n2 * (thick / 2), mid - n2 * (thick / 2)
    nr, nc = rows, len(f)
    idx = np.arange(nr * nc).reshape(nr, nc)
    q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    Pt = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)])
    gn = np.cross(Pt[tri[:, 1]] - Pt[tri[:, 0]], Pt[tri[:, 2]] - Pt[tri[:, 0]])
    if (gn * n2.reshape(-1, 3)[tri[:, 0]]).sum() < 0:                       # top sheet must face +n
        tri = tri[:, ::-1]
    off = nr * nc
    side = []
    for a_, b_ in _boundary(tri):                                           # directed boundary edge a->b of the top sheet
        side += [[b_, a_, a_ + off], [b_, a_ + off, b_ + off]]
    F = np.concatenate([tri, tri[:, ::-1] + off, np.array(side)])
    mesh = Mesh(Pt, F, material_ids=np.zeros(len(F), np.int32), name=name)
    vol = float(np.einsum("ij,ij->i", Pt[F[:, 0]], np.cross(Pt[F[:, 1]], Pt[F[:, 2]])).sum() / 6)
    if vol < 0:
        mesh = mesh.replace(faces=F[:, ::-1])
    return mesh


def _boundary(tri):
    """Directed boundary edges (a, b) of a triangle sheet: edges whose reverse does not occur."""
    E = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    have = {(int(a), int(b)) for a, b in E}
    return [(a, b) for a, b in have if (b, a) not in have]


def scale_height(P, N, size=0.03, flow=(0, -1, 0), seed=1, jitter=0.85, bevel=0.3):
    """Shingled scale pattern at surface points P with normals N. Returns (height 0..1, edge 0..1) per point; edge is 1 on plates, 0 in grooves."""
    P = np.asarray(P, np.float64)
    N = np.asarray(N, np.float64)
    lo, hi = P.min(axis=0) - 2 * size, P.max(axis=0) + 2 * size
    cnt = np.maximum(np.ceil((hi - lo) / size).astype(int), 1)
    if int(np.prod(cnt)) > 12_000_000:
        raise SculptError("SCALES_TOO_FINE", f"size={size} needs {int(np.prod(cnt))} lattice cells", "raise size= or restrict the region with slot=")
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(*[np.arange(c) for c in cnt], indexing="ij"), -1).reshape(-1, 3)
    C = lo + (g + 0.5 + (rng.random(g.shape) - 0.5) * jitter) * size
    tree = cKDTree(C)
    dist, ids = tree.query(P, k=2, workers=-1)
    F1, F2 = dist[:, 0], np.maximum(dist[:, 1], 1e-9)
    e = np.clip(1.0 - F1 / F2, 0.0, 1.0)                                   # 1 at a plate centre, 0 on the cell border
    plate = np.clip(e / max(bevel, 1e-3), 0, 1)
    plate = plate * plate * (3 - 2 * plate)
    q = P - C[ids[:, 0]]
    q -= (q * N).sum(-1, keepdims=True) * N
    fl = np.asarray(flow, float)
    fl = fl / max(np.linalg.norm(fl), 1e-9)
    ft = fl - (N @ fl)[:, None] * N                                         # flow direction projected on the surface
    ft /= np.maximum(np.linalg.norm(ft, axis=1, keepdims=True), 1e-6)
    t = np.clip((q * ft).sum(-1) / (0.5 * size), -1, 1)
    return plate * (0.35 + 0.65 * (0.5 + 0.5 * t)), e
