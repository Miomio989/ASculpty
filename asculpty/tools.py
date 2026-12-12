"""Vectorised modeling tools on the immutable triangle `Mesh` (every function returns a new Mesh).

Order of work matters: topology-changing tools (extrude, inset, subdivide, mirror, delete) drop UVs and skin
because they would go stale; model first, then UV, then rig/skin.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .mesh import Mesh
from .operations import rotation_matrix

FALLOFFS = ("smooth", "linear", "sharp", "const", "sphere")


def falloff(t, kind="smooth"):
    t = np.asarray(t, dtype=np.float64)
    inside = t < 1
    s = np.clip(1 - t, 0, 1)
    if kind == "linear":
        f = s
    elif kind == "sharp":
        f = s * s
    elif kind == "const":
        f = np.ones_like(t)
    elif kind == "sphere":
        f = np.sqrt(np.clip(1 - t * t, 0, 1))
    else:
        f = s * s * (3 - 2 * s)
    return np.where(inside, f, 0.0)


def f64(mesh):
    return mesh.positions.astype(np.float64)


def vertex_mask(mesh, faces=None, verts=None):
    m = np.zeros(len(mesh.positions), bool)
    if faces is not None:
        m[mesh.faces[np.asarray(faces, int)].ravel()] = True
    if verts is not None:
        m[np.asarray(verts, int)] = True
    return m


def face_mask_all_verts(mesh, vmask):
    return vmask[mesh.faces].all(axis=1)


def soft_weights(mesh, vmask, radius=0.0, kind="smooth"):
    n = len(mesh.positions)
    if vmask is None:
        return np.ones(n)
    w = vmask.astype(np.float64)
    if radius > 0 and vmask.any() and not vmask.all():
        P = f64(mesh)
        d, _ = cKDTree(P[vmask]).query(P[~vmask])
        w[~vmask] = falloff(d / radius, kind)
    return w


def translate_m(t):
    m = np.eye(4)
    m[:3, 3] = t
    return m


def scale_m(s):
    return np.diag([*np.broadcast_to(np.asarray(s, float), 3), 1.0])


def euler_m(deg):
    m = np.eye(4)
    m[:3, :3] = rotation_matrix(deg)
    return m


def reflect_m(axis):
    s = np.ones(3)
    s[axis] = -1
    return scale_m(s)


def transform_weighted(mesh, w, M, pivot):
    P = f64(mesh)
    q = (P - pivot) @ M[:3, :3].T + M[:3, 3] + pivot
    return mesh.replace(positions=P + (q - P) * w[:, None])


def mirror_vertex_set(mesh, vmask, axis, tol):
    """Vertices that are the mirror image (across axis=0) of the masked ones."""
    P = f64(mesh)
    tree = cKDTree(P)
    Q = P[vmask].copy()
    Q[:, axis] *= -1
    d, idx = tree.query(Q)
    out = np.zeros(len(P), bool)
    out[idx[d <= tol]] = True
    return out


def compact(mesh):
    used = np.unique(mesh.faces)
    remap = np.full(len(mesh.positions), -1, np.int64)
    remap[used] = np.arange(len(used))
    ch = {"positions": mesh.positions[used], "faces": remap[mesh.faces]}
    for k in ("joints", "weights"):
        if getattr(mesh, k) is not None:
            ch[k] = getattr(mesh, k)[used]
    return mesh.replace(**ch)


def _edges(F):
    return np.concatenate((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))


def adjacency(mesh):
    n, e = len(mesh.positions), _edges(mesh.faces)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    A.data[:] = 1.0
    return A


def boundary_vertices(mesh):
    e = np.sort(_edges(mesh.faces), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = np.zeros(len(mesh.positions), bool)
    b[u[c == 1].ravel()] = True
    return b


def smooth(mesh, w=None, iters=2, lam=0.5, mu=-0.53, pin_boundary=True):
    """Taubin (shrink-free) smoothing; w = per-vertex blend 0..1."""
    A = adjacency(mesh)
    deg = np.asarray(A.sum(axis=1)).ravel()
    P = f64(mesh)
    blend = np.ones(len(P)) if w is None else w.astype(np.float64).copy()
    blend[deg == 0] = 0
    if pin_boundary:
        blend[boundary_vertices(mesh)] = 0
    inv = 1 / np.maximum(deg, 1)
    for _ in range(iters):
        for k in (lam, mu):
            P = P + k * blend[:, None] * ((A @ P) * inv[:, None] - P)
    return mesh.replace(positions=P)


def subdivide(mesh, levels=1):
    """Loop subdivision (smooth, 4x triangles). UVs are interpolated; skin is dropped (subdivide before skinning)."""
    for _ in range(levels):
        mesh = _loop(mesh)
    return mesh


def _loop(m):
    P, F, n, nf = f64(m), m.faces, len(m.positions), len(m.faces)
    e = _edges(F)
    third = np.concatenate((F[:, 2], F[:, 0], F[:, 1]))
    uniq, inv, counts = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    opp = np.zeros((len(uniq), 3))
    np.add.at(opp, inv, P[third])
    mid = P[uniq[:, 0]] + P[uniq[:, 1]]
    edge_pts = np.where((counts == 2)[:, None], 3 / 8 * mid + 1 / 8 * opp, 0.5 * mid)
    deg = np.bincount(uniq.ravel(), minlength=n).astype(float)
    nb = np.zeros((n, 3))
    np.add.at(nb, uniq[:, 0], P[uniq[:, 1]])
    np.add.at(nb, uniq[:, 1], P[uniq[:, 0]])
    beta = np.where(deg == 3, 3 / 16, 3 / (8 * np.maximum(deg, 1)))
    newV = (1 - deg * beta)[:, None] * P + beta[:, None] * nb
    be = uniq[counts == 1]
    bdeg = np.bincount(be.ravel(), minlength=n)
    bs = np.zeros((n, 3))
    np.add.at(bs, be[:, 0], P[be[:, 1]])
    np.add.at(bs, be[:, 1], P[be[:, 0]])
    two = bdeg == 2
    newV[two] = 0.75 * P[two] + 0.125 * bs[two]
    newV[(bdeg > 0) & ~two] = P[(bdeg > 0) & ~two]
    e01, e12, e20 = n + inv[:nf], n + inv[nf:2 * nf], n + inv[2 * nf:]
    v0, v1, v2 = F[:, 0], F[:, 1], F[:, 2]
    faces = np.concatenate((np.stack((v0, e01, e20), 1), np.stack((v1, e12, e01), 1), np.stack((v2, e20, e12), 1), np.stack((e01, e12, e20), 1)))
    kw = {}
    if m.material_ids is not None:
        kw["material_ids"] = np.tile(m.material_ids, 4)
    if m.uv is not None:
        u0, u1, u2 = m.uv[:, 0], m.uv[:, 1], m.uv[:, 2]
        m01, m12, m20 = (u0 + u1) / 2, (u1 + u2) / 2, (u2 + u0) / 2
        kw["uv"] = np.concatenate((np.stack((u0, m01, m20), 1), np.stack((u1, m12, m01), 1), np.stack((u2, m20, m12), 1), np.stack((m01, m12, m20), 1)))
    return Mesh(np.concatenate((newV, edge_pts)), faces, name=m.name, **kw)


def extrude(mesh, fidx, dist=0.1, scale=1.0):
    """Extrude a connected face region along its averaged vertex normals; boundary gets side walls."""
    P, F, n = f64(mesh), mesh.faces.copy(), len(mesh.positions)
    sel = np.asarray(fidx, int)
    sf = F[sel]
    fn = np.cross(P[sf[:, 1]] - P[sf[:, 0]], P[sf[:, 2]] - P[sf[:, 0]])
    verts = np.unique(sf.ravel())
    vn = np.zeros((n, 3))
    for k in range(3):
        np.add.at(vn, sf[:, k], fn)
    nl = np.linalg.norm(vn[verts], axis=1, keepdims=True)
    vn[verts] = vn[verts] / np.maximum(nl, 1e-20)
    ctr = P[verts].mean(axis=0)
    remap = np.full(n, -1, np.int64)
    remap[verts] = n + np.arange(len(verts))
    newP = ctr + (P[verts] - ctr) * scale + vn[verts] * dist
    e = _edges(sf)
    owner = np.tile(sel, 3)
    key, rkey = e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]
    b = ~np.isin(rkey, key)
    a_, b_ = e[b, 0], e[b, 1]
    walls = np.concatenate((np.stack((remap[b_], remap[a_], a_), 1), np.stack((remap[b_], a_, b_), 1)))
    F[sel] = remap[sf]
    mats = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(F), np.int32)
    out = Mesh(np.concatenate((P, newP)), np.concatenate((F, walls)), material_ids=np.concatenate((mats, np.tile(mats[owner[b]], 2))), name=mesh.name)
    return compact(out)


def inset(mesh, fidx, t=0.25, depth=0.0):
    """Individual inset: each selected triangle gets an inner triangle (shrunk by t toward its centre)."""
    P, F, n = f64(mesh), mesh.faces.copy(), len(mesh.positions)
    sel = np.asarray(fidx, int)
    tri = F[sel]
    c = P[tri].mean(axis=1)
    nrm = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    inner = (P[tri] + (c[:, None] - P[tri]) * t) + nrm[:, None] * depth
    k = len(sel)
    ids = n + np.arange(3 * k).reshape(k, 3)
    F[sel] = ids
    rings = []
    for i in range(3):
        j = (i + 1) % 3
        rings.append(np.stack((tri[:, i], tri[:, j], ids[:, j]), 1))
        rings.append(np.stack((tri[:, i], ids[:, j], ids[:, i]), 1))
    mats = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(F), np.int32)
    return Mesh(np.concatenate((P, inner.reshape(-1, 3))), np.concatenate((F, *rings)), material_ids=np.concatenate((mats, np.tile(mats[sel], 6))), name=mesh.name)


def mirror(mesh, axis, at=0.0, eps=1e-5, keep=None):
    """Mirror across the plane axis=at. keep='pos'|'neg' first discards the other half. Seam vertices are welded."""
    P, F = f64(mesh), mesh.faces
    mats = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(F), np.int32)
    if keep:
        c = P[F][:, :, axis].mean(axis=1) - at
        mask = c >= -eps if keep == "pos" else c <= eps
        F, mats = F[mask], mats[mask]
    P = P.copy()
    P[np.abs(P[:, axis] - at) <= eps, axis] = at
    Q = P.copy()
    Q[:, axis] = 2 * at - Q[:, axis]
    n = len(P)
    out = Mesh(np.concatenate((P, Q)), np.concatenate((F, F[:, ::-1] + n)), material_ids=np.concatenate((mats, mats)), name=mesh.name)
    return compact(out.clean(eps))


def delete_faces(mesh, fidx):
    keep = np.ones(len(mesh.faces), bool)
    keep[np.asarray(fidx, int)] = False
    return compact(_subset(mesh, keep))


def _subset(mesh, mask):
    ch = {"faces": mesh.faces[mask]}
    if mesh.uv is not None:
        ch["uv"] = mesh.uv[mask]
    if mesh.material_ids is not None:
        ch["material_ids"] = mesh.material_ids[mask]
    return mesh.replace(**ch)


def extract_faces(mesh, fidx):
    mask = np.zeros(len(mesh.faces), bool)
    mask[np.asarray(fidx, int)] = True
    return compact(_subset(mesh, mask))                     # skin weights travel with the vertices (clothes inherit them)


def offset_normals(mesh, w, d):
    P = f64(mesh)
    P += mesh.vertex_normals().astype(np.float64) * ((np.ones(len(P)) if w is None else w) * d)[:, None]
    return mesh.replace(positions=P)


def solidify(mesh, t, offset=-1.0):
    """Thickness shell (clothes): inner copy offset along normals by t*offset, reversed; rim quads on open borders."""
    P, F, n = f64(mesh), mesh.faces, len(mesh.positions)
    Q = P + mesh.vertex_normals().astype(np.float64) * (t * offset)
    e = _edges(F)
    uniq, inv, counts = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    be = e[counts[inv.reshape(-1)] == 1]
    a, b = be[:, 0], be[:, 1]
    rim = np.concatenate((np.stack((b, a, a + n), 1), np.stack((b, a + n, b + n), 1)))
    mats = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(F), np.int32)
    owner = np.tile(np.arange(len(F)), 3)[counts[inv.reshape(-1)] == 1]
    return Mesh(np.concatenate((P, Q)), np.concatenate((F, F[:, ::-1] + n, rim)), material_ids=np.concatenate((mats, mats, np.tile(mats[owner], 2))), name=mesh.name)


def deform(mesh, kind, axis, amount, lo, hi, w=None, direction=None, pivot=(0, 0, 0)):
    """bend/twist (degrees), taper/stretch (scale delta) along `axis` over [lo, hi]; weights w optional."""
    P = f64(mesh)
    A = axis
    D = (A + 1) % 3 if direction is None else direction
    Pp = 3 - A - D
    L = (hi - lo) or 1.0
    s = P[:, A] - lo
    t = np.clip(s / L, 0, 1)
    Q = P.copy()
    piv = np.asarray(pivot, float)
    if kind == "taper":
        k = 1 + amount * t
        for ax in (D, Pp):
            Q[:, ax] = piv[ax] + (P[:, ax] - piv[ax]) * k
    elif kind == "twist":
        ang = np.radians(amount) * t
        d, e = P[:, D] - piv[D], P[:, Pp] - piv[Pp]
        Q[:, D] = piv[D] + d * np.cos(ang) - e * np.sin(ang)
        Q[:, Pp] = piv[Pp] + d * np.sin(ang) + e * np.cos(ang)
    elif kind == "bend":
        k = np.radians(amount) / L
        if abs(k) > 1e-9:
            sc = np.clip(s, 0, L)
            rem = s - sc
            th = k * sc
            R = 1 / k
            r = R - (P[:, D] - piv[D])
            Q[:, A] = lo + r * np.sin(th)
            Q[:, D] = piv[D] + R - r * np.cos(th)
            the = np.where(rem > 0, k * L, 0.0)
            Q[:, A] += rem * np.cos(the)
            Q[:, D] += rem * np.sin(the)
    elif kind == "stretch":
        Q[:, A] = lo + s * (1 + amount)
    else:
        raise ValueError("deform kind must be bend|twist|taper|stretch")
    wv = np.ones(len(P)) if w is None else w
    return mesh.replace(positions=P + (Q - P) * wv[:, None])


def sculpt_dab(P, VN, A, center, radius, strength, brush, direction=(0, 0, 0), kind="smooth"):
    """One brush dab on float64 positions P (modified in place, reads from a snapshot). Returns hit count."""
    src = P.copy()
    d = np.linalg.norm(src - center, axis=1)
    idx = np.flatnonzero(d < radius)
    if not len(idx):
        return 0
    w = falloff(d[idx] / radius, kind)
    n = VN[idx]
    if brush == "grab":
        P[idx] += np.asarray(direction, float) * w[:, None]
    elif brush == "inflate":
        P[idx] += n * (strength * w)[:, None]
    elif brush == "smooth":
        deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)
        avg = (A @ src)[idx] / deg[idx, None]
        P[idx] = src[idx] + (avg - src[idx]) * np.clip(strength * w, 0, 1)[:, None]
    elif brush == "pinch":
        dv = center - src[idx]
        tan = dv - n * np.sum(dv * n, axis=1, keepdims=True)
        P[idx] = src[idx] + tan * np.clip(strength * w, 0, 1)[:, None]
    elif brush == "flatten":
        pn = (n * w[:, None]).sum(axis=0)
        pn /= max(np.linalg.norm(pn), 1e-12)
        pc = (src[idx] * w[:, None]).sum(axis=0) / max(w.sum(), 1e-12)
        P[idx] = src[idx] - pn * (np.sum((src[idx] - pc) * pn, axis=1) * np.clip(strength * w, 0, 1))[:, None]
    else:
        raise ValueError("brush must be grab|inflate|smooth|pinch|flatten")
    return len(idx)


def fix_winding(mesh):
    """Make winding consistent per connected shell and orient closed shells outward. Returns (mesh, flipped_faces)."""
    F, nf, n = mesh.faces.copy(), len(mesh.faces), len(mesh.positions)
    e = _edges(F)
    fid = np.tile(np.arange(nf), 3)
    sign = np.where(e[:, 0] < e[:, 1], 1, -1)
    key = np.minimum(e[:, 0], e[:, 1]) * n + np.maximum(e[:, 0], e[:, 1])
    order = np.argsort(key, kind="stable")
    ks, fs, ss = key[order], fid[order], sign[order]
    nbrs = [[] for _ in range(nf)]
    i = 0
    while i < len(ks) - 1:
        if ks[i] == ks[i + 1] and (i + 2 >= len(ks) or ks[i + 2] != ks[i]):
            same = ss[i] == ss[i + 1]
            nbrs[fs[i]].append((fs[i + 1], same))
            nbrs[fs[i + 1]].append((fs[i], same))
            i += 2
        else:
            i += 1
    flip = np.zeros(nf, bool)
    comp = np.full(nf, -1)
    c = 0
    for s in range(nf):
        if comp[s] >= 0:
            continue
        comp[s], stack = c, [s]
        while stack:
            f = stack.pop()
            for g, same in nbrs[f]:
                if comp[g] < 0:
                    comp[g], flip[g] = c, flip[f] ^ same
                    stack.append(g)
        c += 1
    F[flip] = F[flip][:, ::-1]
    P = f64(mesh)
    vol = np.einsum("ij,ij->i", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])) / 6
    cv = np.bincount(comp, weights=vol, minlength=c)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    open_comp = np.zeros(c, bool)
    open_comp[comp[fid[cnt[inv.reshape(-1)] != 2]]] = True      # shells with border / non-manifold edges have no inside
    neg = ((cv < 0) & ~open_comp)[comp]
    F[neg] = F[neg][:, ::-1]
    flip ^= neg
    kw = {"faces": F}
    if mesh.uv is not None:
        uv = mesh.uv.copy()
        uv[flip] = uv[flip][:, ::-1]
        kw["uv"] = uv
    return mesh.replace(**kw), int(flip.sum())


def shells(mesh):
    """Connected components: (count, per-face label)."""
    from scipy.sparse.csgraph import connected_components
    n = len(mesh.positions)
    e = _edges(mesh.faces)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    count, lab = connected_components(g, directed=False)
    return count, lab[mesh.faces[:, 0]]


def face_neighbors(mesh):
    """Edge-adjacent face pairs as an (E,2) int array (each manifold edge once)."""
    F = mesh.faces
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks, fs = key[order], fid[order]
    same = np.flatnonzero((ks[1:] == ks[:-1]).all(axis=1))
    return np.stack((fs[same], fs[same + 1]), axis=1)


def smooth_region(mesh, mask, iters=2, lo=0.40, hi=0.60):
    """Majority-vote clean-up of a face selection (removes triangle-scale spurs and pinholes along painted panel borders).

    A selected face leaves the region when under `lo` of its neighbours are selected; an unselected face joins when over `hi` are."""
    mask = np.asarray(mask, bool).copy()
    pairs = face_neighbors(mesh)
    deg = np.bincount(pairs.ravel(), minlength=len(mask)).astype(float)
    for _ in range(max(0, int(iters))):
        cnt = np.zeros(len(mask))
        np.add.at(cnt, pairs[:, 0], mask[pairs[:, 1]])
        np.add.at(cnt, pairs[:, 1], mask[pairs[:, 0]])
        frac = cnt / np.maximum(deg, 1)
        mask = np.where(mask, frac >= lo, frac > hi)
    return mask


def drop_bowties(mesh, mask, max_iter=12):
    """Remove faces around pinch ("bow-tie") vertices of a face selection until its border is a set of simple loops.

    A border vertex of a manifold open patch has exactly two border edges; more means two fans touch at one point, which
    solidify() would turn into non-manifold edges. Returns (mask, number_of_faces_dropped)."""
    mask = np.asarray(mask, bool).copy()
    F, dropped = mesh.faces, 0
    for _ in range(max_iter):
        sub = F[mask]
        if not len(sub):
            break
        e = np.sort(np.concatenate([sub[:, [0, 1]], sub[:, [1, 2]], sub[:, [2, 0]]]), axis=1)
        uniq, cnt = np.unique(e, axis=0, return_counts=True)
        border = uniq[cnt == 1]
        per_vertex = np.bincount(border.ravel(), minlength=len(mesh.positions))
        bad = per_vertex > 2
        if not bad.any():
            break
        kill = mask & bad[F].any(axis=1)
        dropped += int(kill.sum())
        mask &= ~kill
    return mask, dropped


def smooth_border(mesh, iters=8, lam=0.5, mu=-0.53):
    """Taubin-smooth ONLY the open-border vertices along their border loops (removes the triangle-scale sawtooth of a cut
    garment edge, e.g. a neckline or cuff) without shrinking the loop. Interior vertices are untouched."""
    F = mesh.faces
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    b = uniq[cnt == 1]
    if not len(b):
        return mesh
    n = len(mesh.positions)
    P = mesh.positions.astype(np.float64).copy()
    deg = np.bincount(b.ravel(), minlength=n).astype(float)
    on = deg > 0
    for k in range(max(0, int(iters)) * 2):
        w = lam if k % 2 == 0 else mu
        acc = np.zeros_like(P)
        np.add.at(acc, b[:, 0], P[b[:, 1]])
        np.add.at(acc, b[:, 1], P[b[:, 0]])
        avg = acc[on] / deg[on, None]
        P[on] += w * (avg - P[on])
    return mesh.replace(positions=P.astype(mesh.positions.dtype))
