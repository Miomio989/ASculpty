"""SDF-guided refinement: split a marching-cubes mesh and snap the new vertices onto the exact blob surface.

A blob grid is limited to ~320 samples per axis, so a 2.4 m character meshes at >= 7.5 mm and fine forms (nostril rims, horn ridges, brow
folds) are lost or stair-stepped. Midpoint subdivision followed by a few Newton steps on the *analytic* node field recovers the exact
iso-surface at 2x/4x the grid density without a bigger grid (memory stays bounded: all evaluation is chunked and restricted to node boxes).
"""
import numpy as np

from .blob import expand, node_bounds, node_distance
from .mesh import Mesh
from .surface import smooth_min


def sdf_at(nodes, P, pad, chunk=250_000):
    """Composite signed distance of expanded `nodes` at points P (n,3); same truncation rules as `blob.build` (node box + k + pad)."""
    P = np.asarray(P, np.float64)
    out = np.full(len(P), 1e3)
    for v0 in range(0, len(P), chunk):
        Q = P[v0:v0 + chunk]
        vals = np.full(len(Q), 1e3)
        for n in nodes:
            a, b = node_bounds(n)
            k = float(n.get("k", 0.0))
            m = k + pad
            idx = np.flatnonzero(np.all((Q >= a - m) & (Q <= b + m), axis=1))
            if not len(idx):
                continue
            d = node_distance(n, Q[idx, 0], Q[idx, 1], Q[idx, 2])
            cur = vals[idx]
            vals[idx] = smooth_min(cur, d, k) if n.get("op", "add") == "add" else -smooth_min(-cur, d, k)
        out[v0:v0 + chunk] = vals
    return out


def region_ids(nodes, P, chunk=200_000):
    """Region index (first-appearance order of additive tags, as in `blob.build`) of the nearest additive node for each point."""
    adds = [n for n in nodes if n.get("op", "add") == "add"]
    tags = [n.get("tag", "body") for n in adds]
    slots = list(dict.fromkeys(tags))
    lut = np.array([slots.index(t) for t in tags])
    P = np.asarray(P, np.float64)
    best, who = np.full(len(P), np.inf), np.zeros(len(P), np.int64)
    for i, n in enumerate(adds):
        for v0 in range(0, len(P), chunk):
            q = P[v0:v0 + chunk]
            d = node_distance(n, q[:, 0], q[:, 1], q[:, 2])
            better = d < best[v0:v0 + chunk]
            best[v0:v0 + chunk] = np.where(better, d, best[v0:v0 + chunk])
            who[v0:v0 + chunk] = np.where(better, i, who[v0:v0 + chunk])
    return lut[who], slots


def midpoint_subdivide(P, F):
    """1 -> 4 split of every triangle. Returns (positions, faces); new vertices are appended after the old ones."""
    nv = len(P)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = E.min(axis=1).astype(np.int64) * nv + E.max(axis=1)
    uniq, inv = np.unique(key, return_inverse=True)
    nf = len(F)
    inv = inv.reshape(3, nf)
    M = 0.5 * (P[uniq // nv] + P[uniq % nv])
    m01, m12, m20 = nv + inv[0], nv + inv[1], nv + inv[2]
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    F2 = np.concatenate([np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1), np.stack([m20, m12, c], 1), np.stack([m01, m12, m20], 1)])
    return np.concatenate([P, M]), F2


def project(nodes, P, pad, iters=2, h=4e-4, max_step=0.012):
    """Newton projection onto the zero level set: p -= f * g / |g|^2 (forward-difference gradient)."""
    P = np.asarray(P, np.float64).copy()
    for _ in range(iters):
        f = sdf_at(nodes, P, pad)
        g = np.empty_like(P)
        for ax in range(3):
            Q = P.copy()
            Q[:, ax] += h
            g[:, ax] = (sdf_at(nodes, Q, pad) - f) / h
        n2 = np.maximum((g * g).sum(axis=1), 1e-9)
        step = (f / n2)[:, None] * g
        norm = np.linalg.norm(step, axis=1, keepdims=True)
        step = np.where(norm > max_step, step * (max_step / np.maximum(norm, 1e-12)), step)
        P -= np.where(np.abs(f)[:, None] < 0.05, step, 0.0)
    return P


def refine(nodes, mesh, cell, levels=1, iters=2):
    """Subdivide `levels` times, snap onto the analytic surface, recompute region tags per vertex. Returns (mesh, slots)."""
    nodes = expand(nodes)
    P, F = mesh.positions.astype(np.float64), mesh.faces
    pad = 2.0 * cell
    for _ in range(max(0, levels)):
        P, F = midpoint_subdivide(P, F)
        P = project(nodes, P, pad, iters=iters, h=max(2e-4, 0.05 * cell))
    vt, slots = region_ids(nodes, P)
    t = vt[F]
    face = np.where((t[:, 0] == t[:, 1]) | (t[:, 0] == t[:, 2]), t[:, 0], np.where(t[:, 1] == t[:, 2], t[:, 1], t[:, 0]))
    return Mesh(P, F, material_ids=face.astype(np.int32), name=mesh.name), slots
