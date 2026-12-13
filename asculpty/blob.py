"""SDF blobs: a list of smooth-blended primitives becomes ONE watertight surface (no glued parts).

Nodes are plain dicts (JSON-persistable):
  {"t": "sphere"|"ell"|"capsule"|"box", "op": "add"|"sub", "k": blend radius (m), "tag": region name,
   "sym": "x" (also adds the mirror image; tags ending _l become _r), ...shape params}
  sphere: c, r | ell: c, r[3], ax (3 orthonormal axis rows, optional) | capsule: a, b, ra, rb | box: c, h[3], round
Evaluation is restricted to each node's bounding box (+ blend margin), so 60-node characters stay fast.
"""
import numpy as np

from .errors import SculptError
from .surface import Field, smooth_min

TYPES = ("sphere", "ell", "capsule", "box")


def _flip_tag(tag):
    return tag[:-2] + "_r" if tag.endswith("_l") else tag[:-2] + "_l" if tag.endswith("_r") else tag


def expand(nodes):
    out = []
    for n in nodes:
        out.append(n)
        if n.get("sym"):
            ax = "xyz".index(n["sym"])
            m = dict(n, sym=None, tag=_flip_tag(n.get("tag", "body")))
            for key in ("c", "a", "b"):
                if key in m:
                    v = list(m[key])
                    v[ax] = -v[ax]
                    m[key] = v
            if "ax" in m:
                R = np.array(m["ax"], float)
                R[:, ax] *= -1
                m["ax"] = R.tolist()
            out.append(m)
    return out


def node_bounds(n):
    if n["t"] == "sphere":
        c, r = np.array(n["c"]), n["r"]
        return c - r, c + r
    if n["t"] == "ell":
        c, r = np.array(n["c"]), max(n["r"])
        return c - r, c + r
    if n["t"] == "capsule":
        a, b = np.array(n["a"]), np.array(n["b"])
        r = max(n["ra"], n["rb"])
        return np.minimum(a, b) - r, np.maximum(a, b) + r
    c, h = np.array(n["c"]), np.array(n["h"]) + n.get("round", 0)
    return c - h, c + h


def node_distance(n, X, Y, Z):
    """Signed distance (approximate for ellipsoids / tapered capsules) at broadcastable coordinate arrays."""
    t = n["t"]
    if t == "sphere":
        c = n["c"]
        return np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - n["r"]
    if t == "ell":
        c, r = np.array(n["c"], float), np.array(n["r"], float)
        d = np.stack(np.broadcast_arrays(X - c[0], Y - c[1], Z - c[2]), axis=-1)
        if n.get("ax") is not None:
            d = d @ np.array(n["ax"], float).T
        k0 = np.linalg.norm(d / r, axis=-1)
        k1 = np.linalg.norm(d / (r * r), axis=-1)
        return np.where(k1 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -r.min())   # iq's bound-friendly ellipsoid SDF
    if t == "capsule":
        a, b = np.array(n["a"], float), np.array(n["b"], float)
        ab = b - a
        l2 = max(float(ab @ ab), 1e-14)
        px, py, pz = X - a[0], Y - a[1], Z - a[2]
        h = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / l2, 0, 1)
        d = np.sqrt((px - ab[0] * h) ** 2 + (py - ab[1] * h) ** 2 + (pz - ab[2] * h) ** 2)
        return d - (n["ra"] * (1 - h) + n["rb"] * h)
    c, hh, rd = np.array(n["c"]), np.array(n["h"]) - n.get("round", 0), n.get("round", 0)
    q = [np.abs(X - c[0]) - hh[0], np.abs(Y - c[1]) - hh[1], np.abs(Z - c[2]) - hh[2]]
    out = np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q))
    return out + np.minimum(np.maximum.reduce(np.broadcast_arrays(*q)), 0) - rd


def validate(n):
    if n.get("t") not in TYPES:
        raise SculptError("BAD_NODE", f"node type must be one of {'|'.join(TYPES)}")
    for key in {"sphere": ("c", "r"), "ell": ("c", "r"), "capsule": ("a", "b", "ra", "rb"), "box": ("c", "h")}[n["t"]]:
        v = np.asarray(n.get(key, None), dtype=float) if n.get(key) is not None else None
        if v is None or not np.isfinite(v).all() or (key in ("r", "ra", "rb", "h") and np.any(v <= 0)):
            raise SculptError("BAD_NODE", f"{n['t']} needs finite {key} (positive for sizes)")


def bounds_of(nodes, pad):
    lo, hi = None, None
    for n in expand(nodes):
        if n.get("op", "add") != "add":
            continue
        a, b = node_bounds(n)
        lo = a if lo is None else np.minimum(lo, a)
        hi = b if hi is None else np.maximum(hi, b)
    if lo is None:
        raise SculptError("EMPTY_BLOB", "blob has no additive nodes")
    return lo - pad, hi + pad


def fit_cell(nodes, cell, max_samples=320):
    """Smallest cell >= `cell` for which `build` stays within the sampling-grid limit (padding and blend margin included)."""
    nodes = expand(nodes)
    kmax = max([n.get("k", 0) for n in nodes] + [0])
    lo, hi = bounds_of(nodes, 0.0)
    return max(float(cell), float((hi - lo).max() + 2 * kmax) / (max_samples - 12))


def build(nodes, cell=0.015, name="blob", chunk=400_000):
    """Evaluate nodes on a grid with ~`cell` metre spacing and extract the surface. Returns (mesh, slot_names).

    Memory is bounded independently of the grid size: every node is evaluated over its own bounding box in x-slabs of at most `chunk`
    samples (sparse coordinate grids, no dense meshgrid), and region tags use a running arg-min instead of an (verts x nodes) matrix."""
    nodes = expand(nodes)
    for n in nodes:
        validate(n)
    kmax = max([n.get("k", 0) for n in nodes] + [0])
    lo, hi = bounds_of(nodes, kmax + 4 * cell)
    res = int(np.ceil((hi - lo).max() / cell))
    if res > 320:
        raise SculptError("TOO_FINE", f"cell={cell} needs a {res}-sample grid (limit 320)", f"use cell>={(hi - lo).max() / 320:.4f} for this size")
    field = Field(lo, hi, max(16, res))
    vals = np.full(field.shape, 1e3, np.float32)
    xs, ys, zs = field.axes
    for n in nodes:
        a, b = node_bounds(n)
        m = n.get("k", 0) + 2 * cell + (max(field.spacing) if n.get("op", "add") == "sub" else 0)
        sl = []
        for ax, axis in enumerate((xs, ys, zs)):
            i0, i1 = np.searchsorted(axis, [a[ax] - m, b[ax] + m])
            sl.append(slice(max(0, i0 - 1), min(len(axis), i1 + 1)))
        if any(s.stop <= s.start for s in sl):
            continue
        k = float(n.get("k", 0))
        add = n.get("op", "add") == "add"
        per = (sl[1].stop - sl[1].start) * (sl[2].stop - sl[2].start)
        step = max(1, chunk // max(per, 1))
        for x0 in range(sl[0].start, sl[0].stop, step):
            sx = slice(x0, min(x0 + step, sl[0].stop))
            X, Y, Z = np.meshgrid(xs[sx], ys[sl[1]], zs[sl[2]], indexing="ij", sparse=True)
            d = node_distance(n, X, Y, Z)
            cur = vals[sx, sl[1], sl[2]].astype(np.float64)
            vals[sx, sl[1], sl[2]] = (smooth_min(cur, d, k) if add else -smooth_min(-cur, d, k)).astype(np.float32)
    field.values = vals
    mesh = field.to_mesh(name)
    adds = [n for n in nodes if n.get("op", "add") == "add"]
    tags = [n.get("tag", "body") for n in adds]
    slots = list(dict.fromkeys(tags))
    P = mesh.positions.astype(np.float64)
    best, who = np.full(len(P), np.inf), np.zeros(len(P), np.int64)
    for i, n in enumerate(adds):
        for v0 in range(0, len(P), chunk):
            q = P[v0:v0 + chunk]
            d = node_distance(n, q[:, 0], q[:, 1], q[:, 2])
            better = d < best[v0:v0 + chunk]                    # strict <: ties keep the earlier node, like argmin
            best[v0:v0 + chunk] = np.where(better, d, best[v0:v0 + chunk])
            who[v0:v0 + chunk] = np.where(better, i, who[v0:v0 + chunk])
    vtag = np.array([slots.index(t) for t in tags])[who] if len(P) else np.zeros(0, np.int64)
    t = vtag[mesh.faces]
    face = np.where((t[:, 0] == t[:, 1]) | (t[:, 0] == t[:, 2]), t[:, 0], np.where(t[:, 1] == t[:, 2], t[:, 1], t[:, 0]))
    return mesh.replace(material_ids=face.astype(np.int32)), slots, field.last_cleanup
