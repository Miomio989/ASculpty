"""UV unwrapping: normal-clustered charts, planar projection per chart, shelf packing into 0..1 with margins.

The result is overlap-free (every chart owns its rectangle), seam-aware (charts split at hard normal changes) and
reports stretch, so the agent can decide whether to re-cut. Per-corner UVs are stored, matching the core Mesh.
"""
import numpy as np

from .tools import _edges


def face_adjacency(mesh):
    F, nf = mesh.faces, len(mesh.faces)
    e = _edges(F)
    fid = np.tile(np.arange(nf), 3)
    key = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * len(mesh.positions) + np.maximum(e[:, 0], e[:, 1])
    order = np.argsort(key, kind="stable")
    ks, fs = key[order], fid[order]
    same = np.flatnonzero((ks[:-1] == ks[1:]) & np.r_[True, ks[1:-1] != ks[:-2]] & np.r_[ks[2:] != ks[1:-1], True])
    return fs[same], fs[same + 1]


def smart_unwrap(mesh, angle=66.0, margin=0.006, max_chart_aspect=None):
    """Returns (mesh_with_uv, info dict). `angle` = max deviation (deg) between a chart's mean normal and its faces."""
    P = mesh.positions.astype(np.float64)
    F, nf = mesh.faces, len(mesh.faces)
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    area = np.linalg.norm(n, axis=1) / 2
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    a, b = face_adjacency(mesh)
    nbr = [[] for _ in range(nf)]
    for x, y in zip(a, b, strict=False):
        nbr[x].append(y)
        nbr[y].append(x)
    cosl = np.cos(np.radians(angle))
    chart = np.full(nf, -1)
    c = 0
    for seed in np.argsort(-area):                        # biggest faces seed charts: stable, deterministic
        if chart[seed] >= 0:
            continue
        chart[seed] = c
        acc, stack = n[seed] * area[seed], [seed]
        while stack:
            f = stack.pop()
            mean = acc / max(np.linalg.norm(acc), 1e-20)
            for g in nbr[f]:
                if chart[g] < 0 and n[g] @ mean >= cosl and n[g] @ n[f] >= np.cos(np.radians(angle * 0.7)):
                    chart[g] = c
                    acc += n[g] * area[g]
                    stack.append(g)
        c += 1
    uv = np.zeros((nf, 3, 2))
    boxes = []
    for k in range(c):
        fi = np.flatnonzero(chart == k)
        mean = (n[fi] * area[fi, None]).sum(axis=0)
        mean /= max(np.linalg.norm(mean), 1e-20)
        t = np.cross(mean, [0, 1, 0] if abs(mean[1]) < 0.9 else [1, 0, 0])
        t /= np.linalg.norm(t)
        bt = np.cross(mean, t)
        q = np.stack((P[F[fi]] @ t, P[F[fi]] @ bt), axis=-1)       # (m, 3, 2) planar coordinates in metres
        flat = q.reshape(-1, 2)
        best = None                                                 # rotate the chart to its minimum-area bounding box (packs diagonal limbs tightly)
        for deg in range(0, 90, 3):
            cs, sn = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            R = np.array([[cs, -sn], [sn, cs]])
            ext = np.ptp(flat @ R.T, axis=0)
            if best is None or ext[0] * ext[1] < best[0] - 1e-15:
                best = (ext[0] * ext[1], R)
        q = (flat @ best[1].T).reshape(-1, 3, 2)
        lo = q.reshape(-1, 2).min(axis=0)
        q -= lo
        uv[fi] = q
        boxes.append(q.reshape(-1, 2).max(axis=0))
    boxes = np.array(boxes)
    # texel density: one global scale so all charts share density; shelf pack, tallest first
    total = float((boxes[:, 0] * boxes[:, 1]).sum())
    scale = np.sqrt(0.92 / max(total, 1e-12))
    for _ in range(40):
        pos, ok = _shelf(boxes * scale, margin)
        if ok:
            break
        scale *= 0.94
    for k in range(c):
        fi = chart == k
        uv[fi] = uv[fi] * scale + pos[k]
    # stretch: ratio of UV area to surface area per face, relative to the median (1 = uniform texel density)
    a2 = np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])) / 2
    ratio = a2 / np.maximum(area, 1e-14)
    med = np.median(ratio[area > 1e-12]) if (area > 1e-12).any() else 1
    dens = ratio / max(med, 1e-14)
    info = {"charts": int(c), "coverage": float(a2.sum()), "scale_m_to_uv": float(scale), "stretch_p95": float(np.percentile(np.abs(np.log(np.maximum(dens, 1e-3)))[area > 1e-12], 95)) if (area > 1e-12).any() else 0.0,
            "margin": margin}
    return mesh.replace(uv=np.clip(uv, 0, 1).astype(np.float32)), info


def _shelf(boxes, margin):
    order = np.argsort(-boxes[:, 1])
    pos = np.zeros((len(boxes), 2))
    x = y = row_h = margin
    for i in order:
        w, h = boxes[i] + margin
        if x + w > 1 and x > margin:
            x, y, row_h = margin, y + row_h, 0
        pos[i] = (x, y)
        x += w
        row_h = max(row_h, h)
    return pos, y + row_h <= 1.0 + 1e-9 and (boxes[:, 0] + 2 * margin <= 1).all()


def uv_report(mesh):
    """Coverage (analytic UV area), overlap (rasterised on a 512 grid, as a share of used cells) and range checks."""
    if mesh.uv is None:
        return {"has_uv": False}
    uv = mesh.uv.astype(np.float64)
    res = 512
    area = np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])) / 2
    grid = np.zeros((res, res), np.int32)
    for t in uv:
        lo, hi = np.floor(t.min(0) * res).astype(int), np.ceil(t.max(0) * res).astype(int)
        x0, x1, y0, y1 = max(lo[0], 0), min(hi[0], res), max(lo[1], 0), min(hi[1], res)
        if x1 <= x0 or y1 <= y0:
            continue
        d = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])
        if abs(d) < 1e-14:
            continue
        px, py = (np.arange(x0, x1) + 0.5) / res, ((np.arange(y0, y1) + 0.5) / res)[:, None]
        w0 = ((t[1, 0] - px) * (t[2, 1] - py) - (t[2, 0] - px) * (t[1, 1] - py)) / d
        w1 = ((t[2, 0] - px) * (t[0, 1] - py) - (t[0, 0] - px) * (t[2, 1] - py)) / d
        grid[y0:y1, x0:x1] += (w0 > 0.15) & (w1 > 0.15) & (1 - w0 - w1 > 0.15)     # interior samples only: shared edges never count twice
    used = int((grid > 0).sum())
    over = int((grid > 1).sum())
    return {"has_uv": True, "coverage": float(area.sum()), "overlap_cells": over, "overlap_share": over / max(used, 1),
            "outside": bool((mesh.uv < 0).any() or (mesh.uv > 1).any())}
