"""Crease-aware shading normals (the split-normal / smoothing-angle behaviour of Maya's "soft edge" and Blender's auto-smooth).

A welded vertex that is shared by faces meeting at a sharp angle must NOT get one averaged normal: that is what makes boxes, caps and
panels look like smeared pillows. `corner_normals` returns one normal per face corner: the angle-weighted average of the incident
faces whose normal is within `crease_deg` of the corner's own face, so smooth surfaces stay smooth and hard edges stay crisp.
Used by the software renderer and by the glTF exporter, so the preview and the exported asset shade the same way.
"""
import numpy as np

DEFAULT_CREASE = 45.0


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 1e-20)


def face_normals_and_angles(P, F):
    """Unit face normals (F,3) and the interior angle at each of the three corners (F,3)."""
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    fn = _unit(np.cross(b - a, c - a))
    ang = np.empty((len(F), 3), np.float64)
    for k, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        u, v = _unit(q - p), _unit(r - p)
        ang[:, k] = np.arccos(np.clip((u * v).sum(1), -1.0, 1.0))
    return fn, ang


def corner_normals(P, F, crease_deg=DEFAULT_CREASE, max_pairs=3_000_000):
    """(F,3,3) float32 normals, one per face corner. `crease_deg` <= 0 gives flat shading; >= 180 gives fully smooth vertex normals."""
    P = np.asarray(P, np.float64)
    F = np.asarray(F, np.int64)
    nf = len(F)
    if nf == 0:
        return np.zeros((0, 3, 3), np.float32)
    fn, ang = face_normals_and_angles(P, F)
    if crease_deg <= 0:
        return np.repeat(fn[:, None, :], 3, axis=1).astype(np.float32)
    cos_t = np.cos(np.radians(min(crease_deg, 180.0)))
    v = F.ravel()
    f = np.repeat(np.arange(nf), 3)
    w = (fn[:, None, :] * ang[..., None]).reshape(-1, 3)           # angle-weighted face normal per corner
    vsum = np.zeros((len(P), 3), np.float64)
    np.add.at(vsum, v, w)
    vavg = _unit(vsum)
    out = vavg[v]                                                    # fast path: smooth vertices share one normal
    if crease_deg >= 180:
        return out.reshape(nf, 3, 3).astype(np.float32)
    # a vertex is provably smooth when every incident face lies within crease/2 of the average (then all pairs are within crease)
    half = np.cos(np.radians(crease_deg / 2.0))
    dev = (fn[f] * vavg[v]).sum(1)
    bad_v = np.zeros(len(P), bool)
    bad_v[v[dev < half]] = True
    cand = np.flatnonzero(bad_v[v])                                  # corners at vertices that touch a possible crease
    if not len(cand):
        return out.reshape(nf, 3, 3).astype(np.float32)
    order = cand[np.argsort(v[cand], kind="stable")]
    vs = v[order]
    _, start, count = np.unique(vs, return_index=True, return_counts=True)
    cstart = np.repeat(start, count)                                 # group start (in `order`) for every candidate corner
    ccount = np.repeat(count, count)
    n = len(order)
    cum = np.cumsum(ccount.astype(np.int64))
    lo = 0
    while lo < n:                                                    # chunk by pair count so a huge mesh never needs a giant temp array
        base = cum[lo - 1] if lo else 0
        hi = max(int(np.searchsorted(cum, base + max_pairs, side="right")), lo + 1)
        reps = ccount[lo:hi]
        me = np.repeat(np.arange(lo, hi), reps)
        offs = np.arange(len(me)) - np.repeat(np.cumsum(reps) - reps, reps)
        other = np.repeat(cstart[lo:hi], reps) + offs
        ci, cj = order[me], order[other]
        ok = (fn[f[ci]] * fn[f[cj]]).sum(1) >= cos_t - 1e-9
        acc = np.zeros((hi - lo, 3), np.float64)
        for k in range(3):
            acc[:, k] = np.bincount(me[ok] - lo, weights=w[cj[ok], k], minlength=hi - lo)
        res = _unit(acc)
        keep = np.linalg.norm(res, axis=1) > 0
        out[order[lo:hi][keep]] = res[keep]
        lo = hi
    return out.reshape(nf, 3, 3).astype(np.float32)
