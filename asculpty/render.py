"""Software renderer for visual QA: z-buffered triangles, 2x supersampling, no GPU / OpenGL needed.

A visibility buffer (triangle id + barycentrics per pixel) is rasterised once; all shading modes are then
vectorised per-pixel computations. The agent judges models by looking at these images.
"""
import ctypes
import gc
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import pbr, shading, toon
from .raster import rasterize

# camera azimuth/elevation; the repo convention is -Z forward, so the "front" camera sits at -Z looking toward +Z
VIEWS = {"front": (180, 0), "back": (0, 0), "left": (-90, 0), "right": (90, 0), "top": (0, 90), "bottom": (0, -90),
         "3q": (215, 14), "hero": (204, 5), "3qb": (35, 14), "3ql": (145, 14)}
SHEET = ("front", "3q", "left", "back")
MODES = ("clay", "normal", "mat", "wire", "weights", "uv", "flat", "toon", "pbr")
# Default world-space key light (toward the light): front-left and above. Fixed in the world, not the camera, so every
# panel of a turnaround sheet shares one light rig and cast shadows stay consistent between views.
LIGHT_AZ, LIGHT_EL = 212.0, 34.0
PALETTE = np.array([[0.89, 0.35, 0.33], [0.35, 0.62, 0.89], [0.45, 0.78, 0.40], [0.93, 0.72, 0.25], [0.66, 0.45, 0.85], [0.30, 0.78, 0.76],
                    [0.92, 0.52, 0.70], [0.60, 0.60, 0.60], [0.80, 0.50, 0.30], [0.50, 0.55, 0.90]])


def _label_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def camera_basis(az, el):
    a, e = math.radians(az), math.radians(el)
    pos = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    f = -pos
    up = np.array([0.0, 1.0, 0.0]) if abs(pos[1]) < 0.99 else np.array([0.0, 0.0, -1.0 if pos[1] > 0 else 1.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return pos, r, u, f


def soup(items):
    """items: list of dict(mesh, positions=None, color=(3,) | per-face colors, scalar=per-vertex scalar|None) -> arrays."""
    P, F, C, S, UV, _FM = [], [], [], [], [], []
    off = 0
    for it in items:
        m = it["mesh"]
        p = np.asarray(it.get("positions") if it.get("positions") is not None else m.positions, np.float64)
        P.append(p)
        F.append(m.faces + off)
        col = it.get("color")
        C.append(np.broadcast_to(np.asarray(col if col is not None else (0.72, 0.69, 0.66), float), (len(m.faces), 3)) if np.ndim(col) < 2 else col)
        S.append(it["scalar"] if it.get("scalar") is not None else np.zeros(len(p)))
        UV.append(m.uv if m.uv is not None else np.full((len(m.faces), 3, 2), np.nan, np.float32))
        off += len(p)
    return np.concatenate(P), np.concatenate(F), np.concatenate(C), np.concatenate(S), np.concatenate(UV)


def _pbr_attrs(items):
    """Per-face roughness / metalness for `mode=pbr` (defaults: dielectric, rough 0.6)."""
    R, M = [], []
    for it in items:
        nf = len(it["mesh"].faces)
        R.append(np.broadcast_to(np.asarray(it.get("rough", 0.6), np.float32), (nf,)))
        M.append(np.broadcast_to(np.asarray(it.get("metal", 0.0), np.float32), (nf,)))
    return np.concatenate(R), np.concatenate(M)


def parse_view(v):
    """'front' | '3q' | ... or 'az215' / 'az215el30' / 'az-40el-10' -> (azimuth, elevation) degrees."""
    import re
    if v in VIEWS:
        return VIEWS[v]
    m = re.fullmatch(r"az(-?\d+(?:\.\d+)?)(?:el(-?\d+(?:\.\d+)?))?", v)
    if not m:
        raise ValueError(v)
    return float(m.group(1)), float(m.group(2) or 12)


def _extras(items):
    """Per-face toon attributes: second (bottom) colour, gradient height range, gloss, hair-shine flag, line-group id."""
    C2, YR, GL, SH, GID = [], [], [], [], []
    SF, GM, GC, GR = [], [], [], []
    for gi, it in enumerate(items):
        nf = len(it["mesh"].faces)
        SF.append(np.broadcast_to(np.asarray(it.get("soft", 0.0), np.float32), (nf,)))
        col = it.get("color")
        c1 = np.broadcast_to(np.asarray(col if col is not None else (0.72, 0.69, 0.66), np.float32), (nf, 3)) if np.ndim(col) < 2 else np.asarray(col, np.float32)
        c2 = it.get("color2")
        C2.append(c1 if c2 is None else np.asarray(c2, np.float32))
        yr = it.get("yr")
        YR.append(np.broadcast_to(np.array([0.0, 1.0], np.float32), (nf, 2)) if yr is None else np.asarray(yr, np.float32))
        GL.append(np.broadcast_to(np.asarray(it.get("gloss", 0.0), np.float32), (nf,)))
        SH.append(np.broadcast_to(np.asarray(it.get("shine", 0.0), np.float32), (nf,)))
        GID.append(np.asarray(it["gid"], np.int64) + gi * 1000 if it.get("gid") is not None else np.full(nf, gi * 1000, np.int64))
        GM.append(np.broadcast_to(np.asarray(it.get("gmode", 0.0), np.float32), (nf,)))
        GC.append(np.broadcast_to(np.asarray(it.get("gc", [0.0, 0.0, 0.0]), np.float32), (nf, 3)))
        GR.append(np.broadcast_to(np.asarray(it.get("gr", 1.0), np.float32), (nf,)))
    return tuple(np.concatenate(x) for x in (C2, YR, GL, SH, GID, SF, GM, GC, GR))


def render(items, view="front", size=640, mode="clay", ss=2, persp=0.0, bg=(0.93, 0.94, 0.95), margin=0.08, bounds=None, aspect=None, label=True,
           show_scale=True, tag_color=None, lw=1.0, floor=False, lightaz=None, lightel=None, exposure=1.0, crease=shading.DEFAULT_CREASE):
    """Render one view -> PIL.Image. `bounds` (lo, hi) fixes framing so several views/poses are comparable.
    `lightaz`/`lightel` place the key light in the world (degrees; default LIGHT_AZ/LIGHT_EL), `exposure` scales the pbr result.
    `crease` (degrees) is the smoothing angle: faces meeting at a sharper angle keep a hard edge, smoother joins are shaded as one surface."""
    P, F, C, S, UV = soup(items)
    az, el = VIEWS[view] if isinstance(view, str) else view
    pos, r, u, f = camera_basis(az, el)
    # world-space key light direction (toward the light); converted to view space for the toon N.L term
    lpos = camera_basis(LIGHT_AZ if lightaz is None else lightaz, LIGHT_EL if lightel is None else lightel)[0].astype(np.float32)
    lview = np.array([lpos @ r, lpos @ u, -(lpos @ f)], np.float32)
    lo, hi = (P.min(0), P.max(0)) if bounds is None else (np.asarray(bounds[0], float), np.asarray(bounds[1], float))
    ctr = (lo + hi) / 2
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - ctr
    ext_x, ext_y = np.abs(corners @ r).max() * 2, np.abs(corners @ u).max() * 2
    Wp = int(size * (aspect or (ext_x / max(ext_y, 1e-9) if ext_x / max(ext_y, 1e-9) > 0.6 else 0.6)))
    Wp, Hp = max(64, min(Wp, size * 2)), size
    scale = (1 - 2 * margin) * min(Wp / max(ext_x, 1e-9), Hp / max(ext_y, 1e-9))
    W, H = Wp * ss, Hp * ss
    # pixel budget: a square close-up panel at ss=3 can exceed 7M px and OOM a 2 GB agent box;
    # trade one supersampling step for staying alive (deterministic, still >= 2x AA)
    while W * H > 6_000_000 and ss > 1:
        ss -= 1
        W, H = Wp * ss, Hp * ss
    q = P - ctr
    vx, vy, vz = q @ r, q @ u, q @ f
    dist = 0.0
    if persp > 0:
        dist = np.linalg.norm(hi - lo) / (2 * math.tan(math.radians(persp) / 2)) + 0.0
        k = dist / np.maximum(dist + vz, 1e-3)
        vx, vy = vx * k, vy * k
    sx, sy = (vx * scale * ss + W / 2), (-vy * scale * ss + H / 2)
    # back-face culling: keep faces whose screen winding is CCW (area < 0 in y-down space => front)
    area = (sx[F[:, 1]] - sx[F[:, 0]]) * (sy[F[:, 2]] - sy[F[:, 0]]) - (sx[F[:, 2]] - sx[F[:, 0]]) * (sy[F[:, 1]] - sy[F[:, 0]])
    front = area < 0
    tid_f, bar_f, zb = rasterize(sx, sy, vz, F[front][:, ::-1], W, H)
    idx = np.flatnonzero(front)
    tid = np.where(tid_f >= 0, idx[np.maximum(tid_f, 0)], -1)
    bar = bar_f[..., ::-1]
    hit = tid >= 0
    t = np.maximum(tid, 0).astype(np.int32)
    del tid_f, bar_f, tid
    img = np.empty((H, W, 3), np.float32)
    img[:] = np.array(bg, np.float32) * (1 - 0.12 * np.linspace(0, 1, H, dtype=np.float32))[:, None, None]
    tri = F[t]
    cn = None if mode == "flat" else shading.corner_normals(P, F, crease)   # (F,3,3): split normals, hard edges where faces meet beyond `crease`
    verts_n = None
    P32 = P.astype(np.float32)
    b0, b1, b2 = bar[..., 0:1], bar[..., 1:2], bar[..., 2:3]
    if mode == "flat":
        fn = np.cross(P32[F[:, 1]] - P32[F[:, 0]], P32[F[:, 2]] - P32[F[:, 0]])
        n = fn[t] / np.maximum(np.linalg.norm(fn[t], axis=-1, keepdims=True), 1e-20)
    else:
        n = cn[t, 0] * b0
        n += cn[t, 1] * b1
        n += cn[t, 2] * b2
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)
        del cn
        if mode == "toon":
            sfv = _extras(items)[5]
            if sfv.any():                      # anime shading: blend toward heavily smoothed normals on `soft=` materials (clean, painted-looking shadow shapes)
                verts_n = _vertex_normals(P, F).astype(np.float32)
                ns = _soft_normals(P, F, verts_n)
                n2 = ns[tri[..., 0]] * b0
                n2 += ns[tri[..., 1]] * b1
                n2 += ns[tri[..., 2]] * b2
                sf = sfv[t][..., None]
                n *= (1 - sf)
                n += n2 * sf
                del n2, sf
                n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)
    r32, u32, f32 = r.astype(np.float32), u.astype(np.float32), f.astype(np.float32)
    nv = np.stack((n @ r32, n @ u32, -(n @ f32)), -1)             # view space: x right, y up, z toward the viewer
    base = C[t].astype(np.float32)
    if mode == "pbr":                                              # physically-inspired shading (see pbr.py): full image incl. floor
        R_, M_ = _pbr_attrs(items)
        pbr_img = pbr.render_pbr(P=P, F=F, tri=tri, b0=b0, b1=b1, b2=b2, hit=hit, zb=zb, base=base, rough=R_[t], metal=M_[t], n_world=n,
                                 cam=(ctr, r, u, f, dist), bg=bg, lo=lo, hi=hi, ss=ss, scale=scale, floor=floor, ld=lpos, exposure=exposure)
        hit = np.ones_like(hit)
    toon_shadow = None
    if mode == "toon":
        # cast shadows: one shadow map per view over the whole scene, sampled per pixel (hair, horns, pauldrons and chins
        # now ground the cel bands instead of every surface being lit by its own normal alone)
        wp_t = P32[tri[..., 0]] * b0
        wp_t += P32[tri[..., 1]] * b1
        wp_t += P32[tri[..., 2]] * b2
        sm = pbr.ShadowMap(P, F, lpos.astype(np.float64), res=2048)
        toon_shadow = sm.lit(wp_t.reshape(-1, 3), n.reshape(-1, 3)).reshape(hit.shape).astype(np.float32)
        del sm, wp_t
    del n
    if mode == "toon":
        C2, YR, GL, SH, GID, _SF, GM, GC, GR = _extras(items)
        wy = P32[tri[..., 0], 1] * b0[..., 0]
        wy += P32[tri[..., 1], 1] * b1[..., 0]
        wy += P32[tri[..., 2], 1] * b2[..., 0]
        wp = P32[tri[..., 0]] * b0
        wp += P32[tri[..., 1]] * b1
        wp += P32[tri[..., 2]] * b2
        soft = (_SF[t] > 0.5)
        c2t, yrt = C2[t].astype(np.float32), YR[t].astype(np.float32)
        glt, sht, gmt, gid_t = GL[t].astype(np.float32), SH[t].astype(np.float32), GM[t], GID[t]
        gct, grt = GC[t], GR[t]
        fnw = np.cross(P32[F[:, 1]] - P32[F[:, 0]], P32[F[:, 2]] - P32[F[:, 0]])
        fnw /= np.maximum(np.linalg.norm(fnw, axis=1, keepdims=True), 1e-20)
        fnw_t = fnw[t]
        extent = float(np.linalg.norm(hi - lo))
        # release every large gather/index buffer BEFORE the shading spike: a 900px ss=3 sheet must fit a 2 GB box
        del C2, YR, GL, SH, GID, _SF, GM, GC, GR, fnw, tri, t, bar, b0, b1, b2, verts_n, P32
        col = toon.shade(base, c2t, wy, yrt, glt, sht, nv, ss=ss, wp=wp, gmode=gmt, gc=gct, gr=grt, soft=soft,
                         key=lview, shadow=toon_shadow)
        np.copyto(img, col, where=hit[..., None])
        del c2t, yrt, glt, sht, gmt, gct, grt, wy, wp, nv, base
        if lw > 0:
            img = toon.ink(img, col, hit, zb, gid_t, fnw_t, extent, ss, Hp, lw, no_crease=soft)
        del col, gid_t, fnw_t, soft
    elif mode == "pbr":
        col = pbr_img
    elif mode == "normal":
        col = nv * 0.5 + 0.5
    else:
        if mode == "weights":
            s = (S[tri[..., 0]] * b0[..., 0] + S[tri[..., 1]] * b1[..., 0] + S[tri[..., 2]] * b2[..., 0])
            base = _heat(s)
        elif mode == "uv":
            uvp = UV[t]
            uvv = uvp[..., 0, :] * b0 + uvp[..., 1, :] * b1 + uvp[..., 2, :] * b2
            chk = ((np.floor(uvv[..., 0] * 16) + np.floor(uvv[..., 1] * 16)) % 2)[..., None]
            tint = np.stack((uvv[..., 0], uvv[..., 1], 1 - 0.5 * (uvv[..., 0] + uvv[..., 1])), -1) * 0.5 + 0.5
            base = np.where(np.isnan(uvv[..., :1]), 0.25, (0.35 + 0.55 * chk) * tint)
        key = np.maximum(nv @ np.array([-0.45, 0.55, 0.70]) / 0.98, 0)
        fill = np.maximum(nv @ np.array([0.7, 0.1, 0.4]) / 0.81, 0) * 0.25
        rim = np.clip(1 - nv[..., 2], 0, 1) ** 3 * 0.28
        amb = 0.34 + 0.12 * nv[..., 1]
        light = (key * 0.62 + fill + amb + rim)[..., None]
        col = np.clip(base * light, 0, 1)
        if mode == "wire":
            m = np.minimum(np.minimum(b0, b1), b2)[..., 0]
            wire = np.clip(1 - m / (0.045 * (ss * 0.6 + 0.4)), 0, 1)[..., None] * 0.0
            sp = 1.5 * ss / max(scale * ss, 1e-9)
            pw = _pixel_edge(sx, sy, F[t], bar, 0.9 * ss)
            col = col * 0.55 + 0.25
            col = np.where(pw[..., None], np.array([0.05, 0.1, 0.15], np.float32), col)
            del wire, sp
    if mode != "toon":
        img = np.where(hit[..., None], col, img)
    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((Wp, Hp), Image.LANCZOS)
    d = ImageDraw.Draw(out)
    fnt = _label_font(max(11, size // 40))
    if label:
        d.text((8, 6), view if isinstance(view, str) else f"az{az:g} el{el:g}", fill=(30, 30, 40), font=fnt)
    if show_scale and persp == 0:
        m = 10 ** math.floor(math.log10(max(ext_y * 0.5, 1e-6)))
        m = m * (5 if ext_y * 0.5 / m >= 5 else 2 if ext_y * 0.5 / m >= 2 else 1)
        L = m * scale
        d.line((10, Hp - 14, 10 + L, Hp - 14), fill=(40, 40, 60), width=2)
        d.line((10, Hp - 18, 10, Hp - 10), fill=(40, 40, 60), width=2)
        d.line((10 + L, Hp - 18, 10 + L, Hp - 10), fill=(40, 40, 60), width=2)
        d.text((14 + L, Hp - 24), f"{m:g} m", fill=(40, 40, 60), font=fnt)
    _release_heap()
    return out


def _release_heap():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _pixel_edge(sx, sy, tri, bar, width):
    """True where a pixel lies within `width` px of a triangle edge (screen-space, from barycentrics)."""
    x = [sx[tri[..., k]] for k in range(3)]
    y = [sy[tri[..., k]] for k in range(3)]
    area = np.abs((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])) + 1e-9
    near = np.full(area.shape, np.inf)
    for k in range(3):
        j, m = (k + 1) % 3, (k + 2) % 3
        edge_len = np.hypot(x[j] - x[m], y[j] - y[m]) + 1e-9
        near = np.minimum(near, bar[..., k] * area / edge_len)       # distance to the edge opposite vertex k
    return near < width


def _vertex_normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = np.zeros_like(P)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def _soft_normals(P, F, vn, iters=40):
    """Vertex normals diffused over the mesh graph (self + 1-ring average, `iters` times): large flat-looking shading shapes."""
    from scipy import sparse
    n = len(P)
    e = np.concatenate((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    A = sparse.coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32) + sparse.identity(n, dtype=np.float32, format="csr")
    M = sparse.diags(1.0 / np.asarray(A.sum(axis=1)).ravel()) @ A
    ns = vn.astype(np.float32)
    for _ in range(iters):
        ns = M @ ns
        ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-12)
    return ns


def _heat(s):
    s = np.clip(s, 0, 1)[..., None]
    stops = np.array([[0.1, 0.1, 0.55], [0.1, 0.55, 0.9], [0.2, 0.8, 0.3], [0.95, 0.9, 0.2], [0.9, 0.15, 0.1]], np.float32)
    x = s * (len(stops) - 1)
    i = np.clip(np.floor(x[..., 0]).astype(int), 0, len(stops) - 2)
    t = x - i[..., None]
    return stops[i] * (1 - t) + stops[i + 1] * t


def sheet(images, pad=6, bg=(236, 238, 241)):
    h = max(i.height for i in images)
    w = sum(i.width for i in images) + pad * (len(images) + 1)
    out = Image.new("RGB", (w, h + 2 * pad), bg)
    x = pad
    for im in images:
        out.paste(im, (x, pad))
        x += im.width + pad
    return out


def uv_layout(mesh, size=1024, mode="area"):
    """UV island layout image (island fill coloured by stretch: green = good, red = distorted)."""
    img = Image.new("RGB", (size, size), (28, 30, 36))
    d = ImageDraw.Draw(img)
    for i in range(0, size + 1, size // 8):
        d.line((i, 0, i, size), fill=(46, 49, 58))
        d.line((0, i, size, i), fill=(46, 49, 58))
    if mesh.uv is None:
        return img
    P = mesh.positions[mesh.faces].astype(np.float64)
    a3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    uv = mesh.uv.astype(np.float64)
    a2 = np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])) / 2
    ratio = (a2 / np.maximum(a3, 1e-12))
    ratio = ratio / max(np.median(ratio[a3 > 1e-12]) if (a3 > 1e-12).any() else 1, 1e-12)
    for t in range(len(mesh.faces)):
        pts = [(float(u) * size, (1 - float(v)) * size) for u, v in uv[t]]
        dev = min(1.0, abs(math.log(max(ratio[t], 1e-3))) / 1.2)
        d.polygon(pts, fill=(int(60 + 180 * dev), int(150 - 70 * dev), 80), outline=(10, 12, 16))
    return img
