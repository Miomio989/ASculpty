"""`view mode=pbr`: physically-inspired software shading for look-dev (realtime hero shots, CGi renders, room cutaways).

Per hit pixel: GGX specular + Lambert diffuse (metal/rough from the material), one shadowed key light (shadow map,
normal-offset, PCF), cool fill, hemisphere + environment-reflection ambient scaled by screen-space ambient occlusion,
filmic tonemap, sRGB output. Optional studio floor (`floor=1`) catches the contact shadow. Everything is vectorised
numpy on the hit pixels only; the light rig is attached to the camera so every panel of a sheet is lit alike.
"""
import math

import numpy as np

from .raster import rasterize


def _lin(c):
    return np.power(np.clip(c, 0, 1), 2.2)


def _tonemap(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14           # ACES fit (Narkowicz)
    y = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)
    return np.power(y, 1 / 2.2)


def light_dir(r, u, f):
    """Direction TOWARD the key light: camera's upper-left, slightly in front."""
    v = -0.50 * r + 0.78 * u - 0.62 * f
    return v / np.linalg.norm(v)


class ShadowMap:
    def __init__(self, P, F, ld, res=2048, lo=None, hi=None):
        up = np.array([0.0, 1.0, 0.0]) if abs(ld[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
        self.r = np.cross(up, ld)
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(ld, self.r)
        self.ld = ld
        lx, ly, lz = P @ self.r, P @ self.u, P @ -ld
        self.x0, self.y1 = lx.min(), ly.max()
        ext = max(lx.max() - lx.min(), ly.max() - ly.min(), 1e-6) * 1.02
        self.res = res
        self.sc = (res - 2) / ext
        self.texel = 1.0 / self.sc
        _, _, self.zb = rasterize((lx - self.x0) * self.sc + 1, (self.y1 - ly) * self.sc + 1, lz, F, res, res)

    def lit(self, wp, n, soft=1.0):
        """1 = lit, 0 = shadowed; wp (N,3), n (N,3). Normal-offset + slope-scaled bias, 4x4 PCF (wider for `soft`)."""
        wp = wp + n * (self.texel * 2.2)
        sx = (wp @ self.r - self.x0) * self.sc + 1
        sy = (self.y1 - wp @ self.u) * self.sc + 1
        sz = wp @ -self.ld - self.texel * 1.5
        res, zb, acc = self.res, self.zb, np.zeros(len(wp), np.float32)
        taps = [(i - 1.5, j - 1.5) for i in range(4) for j in range(4)]
        for dx, dy in taps:
            ix = np.clip((sx + dx * soft).astype(np.int32), 0, res - 1)
            iy = np.clip((sy + dy * soft).astype(np.int32), 0, res - 1)
            acc += (sz <= zb[iy, ix])
        return acc / len(taps)


def ssao(zb, radius_px, radius_w, strength=0.85, n_dir=10):
    """Depth-only ambient occlusion in screen space. zb: (H,W) view depth (inf = empty). Returns (H,W) float32 in 0..1."""
    H, W = zb.shape
    big = np.where(np.isfinite(zb), zb, 1e9).astype(np.float32)
    pad = int(math.ceil(radius_px)) + 1
    zp = np.pad(big, pad, mode="edge")
    occ = np.zeros((H, W), np.float32)
    n = 0
    for ring, rr in enumerate((0.35, 0.7, 1.0)):
        for k in range(n_dir):
            ang = (k + 0.5 * (ring % 2)) * 2 * math.pi / n_dir
            dx, dy = int(round(math.cos(ang) * radius_px * rr)), int(round(math.sin(ang) * radius_px * rr))
            if dx == 0 and dy == 0:
                continue
            zs = zp[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
            diff = big - zs                                   # > 0: the neighbour is nearer to the camera (an occluder)
            near = np.clip(diff / (0.5 * radius_w) - 0.06, 0, 1) * (diff < 2.2 * radius_w)
            occ += near * (1.0 - 0.4 * rr)
            n += 1
    ao = 1.0 - strength * occ / max(n, 1) * 1.6
    return np.clip(ao, 0.0, 1.0).astype(np.float32)


def _env(d, sky, horizon, ground):
    y = d[:, 1:2]
    up = np.clip(y, 0, 1)
    dn = np.clip(-y, 0, 1)
    return horizon * (1 - up - dn) + sky * up + ground * dn


def shade(base, rough, metal, wp, n, view, ld, shadow, ao, key=3.1, exposure=1.0):
    """All arrays are per-pixel (N,..). base: sRGB albedo. Returns display-referred RGB (N,3)."""
    alb = _lin(base)
    rough = np.clip(rough, 0.05, 1.0)[:, None]
    metal = np.clip(metal, 0.0, 1.0)[:, None]
    ndl = np.clip(n @ ld, 0, 1)[:, None]
    ndv = np.clip(np.einsum("ij,j->i", n, view), 1e-3, 1)[:, None]
    h = ld + view
    h = h / np.linalg.norm(h)
    ndh = np.clip(n @ h, 0, 1)[:, None]
    ldh = float(np.clip(ld @ h, 1e-3, 1))
    a = rough * rough
    a2 = a * a
    D = a2 / (math.pi * (ndh ** 2 * (a2 - 1) + 1) ** 2)
    f0 = 0.04 * (1 - metal) + alb * metal
    F = f0 + (1 - f0) * (1 - ldh) ** 5
    # Smith height-correlated masking-shadowing (Schlick-GGX); the (4 ndv ndl) denominator cancels against the cosine
    # term of the directional light, leaving a stable D*G*F/(4 ndv) specular lobe.
    k = a * 0.5
    g1v = ndv / np.maximum(ndv * (1 - k) + k, 1e-4)
    g1l = ndl / np.maximum(ndl * (1 - k) + k, 1e-4)
    G = g1v * g1l
    spec = D * G * F / np.maximum(4.0 * ndv * ndl, 1e-4) * ndl
    diff_col = alb * (1 - metal)
    sh = shadow[:, None]
    key_c = np.array([1.0, 0.95, 0.86], np.float32) * key
    out = diff_col / math.pi * ndl * sh * key_c * math.pi * 0.5 + spec * sh * key_c * 0.5
    # fill from the opposite side (world-space, low), no shadow
    fd = -ld * 0.6 + np.array([0.0, 0.35, 0.0], np.float32) + np.cross(ld, [0.0, 1.0, 0.0]) * 0.8
    fd = fd / np.linalg.norm(fd)
    out += diff_col * np.clip(n @ fd, 0, 1)[:, None] * np.array([0.55, 0.65, 0.85], np.float32) * 0.55
    # ambient: hemisphere diffuse + environment reflection (sky / horizon / ground gradient)
    sky, hor, gnd = np.array([0.50, 0.62, 0.85], np.float32), np.array([0.82, 0.80, 0.76], np.float32), np.array([0.30, 0.26, 0.22], np.float32)
    out += diff_col * _env(n, sky, hor, gnd) * 0.62 * ao[:, None]
    rv = 2 * (n @ view)[:, None] * n - view
    fr = f0 + (np.maximum(1 - rough, f0) - f0) * (1 - ndv) ** 5
    out += fr * _env(rv, sky * 1.6, hor * 1.5, gnd) * (1 - rough * 0.85) ** 2 * ao[:, None] * 0.9
    out += (1 - ndv) ** 4 * sky * 0.08 * ao[:, None]
    return _tonemap(out * exposure)


def floor_pixels(W, H, cam, lo_y, hi, sh, ld, ctr_xz, radius, bg, soft=2.0):
    """Studio ground plane y = lo_y seen through every empty pixel. cam = (ctr, r, u, f, scale_px, dist or 0).
    Returns (mask, rgb) for the pixels (flattened indices) where the ground is visible."""
    ctr, r, u, f, scale, dist = cam
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y = (xs + 0.5 - W / 2) / scale, -(ys + 0.5 - H / 2) / scale
    A = r[1] * X + u[1] * Y
    inv = (1.0 / dist) if dist else 0.0
    den = A * inv + f[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        vz = (lo_y - ctr[1] - A) / den
    ok = np.isfinite(vz) & (vz > -(dist * 0.9 if dist else 1e9)) & (np.abs(den) > 1e-4)
    k = (1 + vz * inv) if dist else 1.0
    pos = ctr[None, None, :] + (r[None, None, :] * X[..., None] + u[None, None, :] * Y[..., None]) * (k[..., None] if dist else 1.0) + f[None, None, :] * vz[..., None]
    d = np.sqrt((pos[..., 0] - ctr_xz[0]) ** 2 + (pos[..., 2] - ctr_xz[1]) ** 2)
    fade = np.clip(1 - (d - radius * 0.9) / (radius * 1.5), 0, 1) ** 1.5
    ok &= fade > 0.01
    return ok, pos, fade


def render_pbr(*, P, F, tri, b0, b1, b2, hit, zb, base, rough, metal, n_world, cam, bg, lo, hi, ss, scale, floor, ld=None, exposure=1.0):
    """Compose the full (H,W,3) float image. Arrays with leading pixel dims already gathered by the caller.
    `ld` = world-space unit vector toward the key light (defaults to the camera rig)."""
    H, W = hit.shape
    ctr, r, u, f, dist = cam
    sc = scale * ss
    view = (-f).astype(np.float32)
    ld = light_dir(r, u, f).astype(np.float32) if ld is None else np.asarray(ld, np.float32)
    sm = ShadowMap(P, F, ld.astype(np.float64), res=2048)
    img = np.empty((H, W, 3), np.float32)
    bgc = np.array(bg, np.float32)
    img[:] = bgc * (1 - 0.12 * np.linspace(0, 1, H, dtype=np.float32))[:, None, None]
    hid = np.flatnonzero(hit.reshape(-1))
    P32 = P.astype(np.float32)
    tr = tri.reshape(-1, 3)[hid]
    wp = (P32[tr[:, 0]] * b0.reshape(-1, 1)[hid] + P32[tr[:, 1]] * b1.reshape(-1, 1)[hid] + P32[tr[:, 2]] * b2.reshape(-1, 1)[hid])
    nw = n_world.reshape(-1, 3)[hid]
    ext = float(np.linalg.norm(hi - lo))
    ao = ssao(zb, radius_px=max(4.0, 0.045 * ext * sc), radius_w=0.045 * ext)
    shadow = sm.lit(wp, nw)
    col = shade(base.reshape(-1, 3)[hid], rough.reshape(-1)[hid], metal.reshape(-1)[hid], wp, nw, view, ld, shadow, ao.reshape(-1)[hid], exposure=exposure)
    out = img.reshape(-1, 3)
    out[hid] = col
    if floor:
        cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
        rad = max(hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]) * 0.75
        okf, pos, fade = floor_pixels(W, H, (ctr, r, u, f, sc, dist), lo[1], hi, sm, ld, (cx, cz), rad, bgc)
        miss = (~hit) & okf
        fi = np.flatnonzero(miss.reshape(-1))
        if len(fi):
            wpf = pos.reshape(-1, 3)[fi].astype(np.float32)
            nf = np.tile(np.array([0, 1, 0], np.float32), (len(fi), 1))
            lit = sm.lit(wpf, nf, soft=3.0)
            sh_soft = 0.30 + 0.70 * lit
            alb = np.array([0.80, 0.82, 0.86], np.float32)
            fcol = shade(np.tile(alb, (len(fi), 1)), np.full(len(fi), 0.85, np.float32), np.zeros(len(fi), np.float32), wpf, nf, view, ld, lit, np.ones(len(fi), np.float32) * (0.85 + 0.15 * lit), exposure=exposure)
            fcol = fcol * (0.78 + 0.22 * sh_soft[:, None])
            fd = fade.reshape(-1)[fi][:, None]
            out[fi] = out[fi] * (1 - fd) + fcol * fd
    return img
