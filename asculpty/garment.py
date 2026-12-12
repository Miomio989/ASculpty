"""Garment tools: exact iso-curve cuts (no triangle-aligned jaggies) and parametric flared skirts / ruffles.

`iso_split` splits every triangle that crosses the zero level set of a per-vertex scalar field, so the surface gets edges that lie exactly
on the curve. Painting or deleting by the sign of the same field then yields perfectly clean borders (necklines, hems, panel edges).
`skirt` builds a closed ring of cloth in cylindrical coordinates: fitted to the body hull at the waist, flared toward the hem, with
fold waves and scalloped hem. Both are pure numpy and deterministic.
"""
import numpy as np

from .errors import SculptError
from .mesh import Mesh


def iso_split(mesh, f, eps=1e-9):
    """Split triangles along f == 0. Returns (mesh, side) with side[face] True where f > 0. UVs are dropped; skin weights of new vertices
    are copied from the nearer endpoint of the split edge."""
    P = mesh.positions.astype(np.float64)
    F = mesh.faces
    f = np.asarray(f, np.float64).copy()
    e = np.concatenate((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    df = np.abs(f[e[:, 0]] - f[e[:, 1]])
    df = df[df > 0]
    snap = max(eps, 0.02 * float(np.median(df))) if len(df) else eps      # vertices this close to the curve stay on their side: no sliver triangles
    f = np.where(np.abs(f) < snap, np.where(f < 0, -snap, snap), f)
    pos = f > 0
    npos = pos[F].sum(axis=1)
    mats = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(F), np.int32)
    cross = np.flatnonzero((npos == 1) | (npos == 2))
    keep = np.flatnonzero((npos == 0) | (npos == 3))
    side_keep = pos[F[keep, 0]]
    if not len(cross):
        return mesh.replace(uv=None), pos[F[:, 0]]
    tri = F[cross]
    lone_is_pos = (npos[cross] == 1)
    k = np.argmax(pos[tri] == lone_is_pos[:, None], axis=1)              # position of the odd-one-out corner
    roll = (k[:, None] + np.arange(3)[None, :]) % 3
    tri = np.take_along_axis(tri, roll, axis=1)                          # cyclic rotation keeps the winding
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    keys = np.sort(np.concatenate((np.stack((a, b), 1), np.stack((a, c), 1))), axis=1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    lo, hi = uniq[:, 0], uniq[:, 1]
    t = f[lo] / (f[lo] - f[hi])
    newP = P[lo] + (P[hi] - P[lo]) * t[:, None]
    n = len(P)
    mab, mac = n + inv[:len(cross)], n + inv[len(cross):]
    nf = np.concatenate((np.stack((a, mab, mac), 1), np.stack((mab, b, c), 1), np.stack((mab, c, mac), 1)))
    apex_side = pos[a]
    side_new = np.concatenate((apex_side, ~apex_side, ~apex_side))
    kw = {}
    if mesh.joints is not None and mesh.weights is not None:
        src = np.where(t < 0.5, lo, hi)
        kw["joints"] = np.concatenate((mesh.joints, mesh.joints[src]))
        kw["weights"] = np.concatenate((mesh.weights, mesh.weights[src]))
    faces = np.concatenate((F[keep], nf))
    ids = np.concatenate((mats[keep], np.tile(mats[cross], 3)))
    out = Mesh(np.concatenate((P, newP)), faces, material_ids=ids, name=mesh.name, **kw)
    return out, np.concatenate((side_keep, side_new))


def _smooth_circ(a, passes, axis, wrap=True):
    for _ in range(passes):
        if wrap:
            a = (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis)) / 4.0
        else:                                                               # open arc: edge-padded, the two ends do not bleed into each other
            pad = [(0, 0)] * a.ndim
            pad[axis] = (1, 1)
            p = np.pad(a, pad, mode="edge")
            n = a.shape[axis]
            sl = lambda s: tuple(slice(s, s + n) if i == axis else slice(None) for i in range(a.ndim))  # noqa: E731
            a = (p[sl(0)] + 2 * a + p[sl(2)]) / 4.0
    return a


def hull_radius(points, cy, band, centre, bins=72):
    """Star-shaped radius of `points` around `centre` (x,z) in the slab |y - cy| < band: max radial distance per angular bin."""
    sel = np.abs(points[:, 1] - cy) < band
    out = np.zeros(bins)
    if not sel.any():
        return out
    q = points[sel]
    dx, dz = q[:, 0] - centre[0], q[:, 2] - centre[1]
    th = np.arctan2(dz, dx)
    r = np.hypot(dx, dz)
    ib = ((th + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    np.maximum.at(out, ib, r)
    if (out == 0).any():                                                    # empty bins (gap between the legs) take their neighbours
        idx = np.flatnonzero(out > 0)
        out = np.interp(np.arange(bins), idx, out[idx], period=bins)
    return _smooth_circ(out, 2, 0)


def skirt(y0, y1, top, hem, centre=(0.0, 0.0), seg=192, rings=30, curve=1.0, folds=0, amp=0.0, fold_pow=1.2, phase=0.0,
          scallops=0, sc_amp=0.0, fit_points=None, pad=0.008, fit_band=0.012, name="skirt", arc=None):
    """Open cloth ring from height y0 (waist) down to y1 (hem). top/hem = (rx, rz) ellipse radii; `curve` shapes the flare
    (<1 bell, >1 tight then flaring); folds/amp = radial wave count / relative depth growing toward the hem; scallops/sc_amp = hem
    lift (metres). fit_points: (n,3) body vertices; every ring is pushed outside their hull (+pad) so the cloth never cuts the body."""
    if rings < 2 or seg < 8:
        raise SculptError("BAD_ARGS", "skirt needs rings>=2 and seg>=8")
    full = arc is None or abs(arc[1] - arc[0]) >= 360.0 - 1e-6
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False) if full else np.radians(np.linspace(arc[0], arc[1], seg))     # arc: degrees about Y (x=cos, z=sin; the front is 270)
    v = np.linspace(0, 1, rings + 1)
    TH, V = np.meshgrid(th, v)                                                # (rings+1, seg)
    s = V ** curve
    rx = top[0] + (hem[0] - top[0]) * s
    rz = top[1] + (hem[1] - top[1]) * s
    r = 1.0 / np.sqrt((np.cos(TH) / rx) ** 2 + (np.sin(TH) / rz) ** 2)
    length = (y0 - y1) - (sc_amp * 0.5 * (1 - np.cos(scallops * TH)) if scallops else 0.0)
    Y = y0 - length * V
    if fit_points is not None:
        bins = 72
        ang = (np.arange(bins) + 0.5) / bins * 2 * np.pi - np.pi
        for i in range(rings + 1):
            hr = hull_radius(fit_points, float(Y[i].mean()), fit_band, centre, bins)
            if hr.max() <= 0:
                continue
            r[i] = np.maximum(r[i], np.interp(TH[i], ang, hr, period=2 * np.pi) + pad)
        r = _smooth_circ(r, 2, 1, wrap=full)
    if folds and amp:
        r = r * (1 + amp * (V ** fold_pow) * np.cos(folds * TH + phase))
    X = centre[0] + r * np.cos(TH)
    Z = centre[1] + r * np.sin(TH)
    P = np.stack((X, Y, Z), -1).reshape(-1, 3)
    idx = np.arange((rings + 1) * seg).reshape(rings + 1, seg)
    a, b = idx[:-1], idx[1:]
    if full:
        a2, b2 = np.roll(a, -1, 1), np.roll(b, -1, 1)
    else:
        a, b, a2, b2 = a[:, :-1], b[:, :-1], idx[:-1][:, 1:], idx[1:][:, 1:]
    F = np.concatenate((np.stack((a, b, b2), -1).reshape(-1, 3), np.stack((a, b2, a2), -1).reshape(-1, 3)))
    m = Mesh(P, F, name=name)
    c0 = m.positions[F[0]].astype(np.float64).mean(axis=0)
    if float(m.face_normals[0] @ (c0 - np.array([centre[0], c0[1], centre[1]]))) < 0:        # outward-facing winding
        m = m.replace(faces=F[:, ::-1])
    return m
