"""Anime / cel shading and thin weighted ink lines for the software renderer (MikuMikuDance / Koikatsu look).

`render.render(..., mode="toon")` rasterises the usual visibility buffer and then calls `shade` (banded light, tinted shadow
colours, hard specular, hair band, rim) and `ink` (screen-space outlines). Everything is vectorised numpy/scipy, no GPU.

Per-material toon attributes (set with `mat NAME color=#top grad=#bottom shine=1 gloss=0.6`):
  color/grad  top / bottom colour; the gradient runs over the material's own height range on the object (plain colour if no grad)
  shine       1 = hair highlight band
  gloss       0..1 strength of the hard anime specular highlight (default derived from roughness)

Outline weights are *classes*, like a painter's line weights, not one uniform stroke (widths in final-image pixels at 900 px
height, scaled with `lw`; deliberately hair-thin): silhouette (outward only, like an inverted-hull outline) > depth overlap > material boundary > crease.
"""
import numpy as np
from scipy import ndimage

KEY = np.array([-0.32, 0.52, 0.80], np.float32)
KEY = KEY / np.linalg.norm(KEY)
RIM_DIR = np.array([0.75, 0.25, -0.45], np.float32)
RIM_DIR = RIM_DIR / np.linalg.norm(RIM_DIR)
HALF = KEY + np.array([0.0, 0.0, 1.0], np.float32)
HALF = HALF / np.linalg.norm(HALF)
LIT_T, DEEP_T, SOFT = 0.12, -0.60, 0.022             # band thresholds on N.L and the (anti-aliasing) softness of each cel edge
SHADE_TINT = np.array([0.80, 0.75, 0.90], np.float32)  # shadow = base * cool tint (Koikatsu-style hue-shifted shadow)
DEEP_TINT = np.array([0.68, 0.62, 0.84], np.float32)   # 2nd band: gentle, not a saturated purple (downward faces stay readable)
WEIGHTS = {"sil": 0.95, "depth": 0.72, "mat": 0.55, "crease": 0.40}


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def shade(base, base2, wy, yr, gloss, shine, nv, ss=3, wp=None, gmode=None, gc=None, gr=None, soft=None, key=None, shadow=None):
    """Per-pixel cel colour. base/base2: (H,W,3) top/bottom colour; wy: world height; yr: (H,W,2) gradient range;
    gloss/shine: (H,W) material factors; nv: view-space unit normals (x right, y up, z toward the viewer).
    `key` = view-space key-light direction (default KEY), `shadow` = (H,W) shadow-map visibility (1 = lit)."""
    if key is None:
        key = KEY
    span = np.maximum(yr[..., 1] - yr[..., 0], 1e-6)
    t = _smooth(0.0, 1.0, (wy - yr[..., 0]) / span)[..., None]
    if gmode is not None and wp is not None and (gmode > 0.5).any():   # radial: top colour at the region centre, bottom at its rim
        d = np.linalg.norm(wp - gc, axis=-1)
        tr = _smooth(0.0, 1.0, 1.0 - np.clip(d / np.maximum(gr, 1e-6), 0.0, 1.0))[..., None]
        t = np.where((gmode > 0.5)[..., None], tr, t)
    col = base2 * (1 - t)
    col += base * t
    ndl = nv @ key
    b1 = _smooth(LIT_T - SOFT, LIT_T + SOFT, ndl)
    b2 = _smooth(DEEP_T - SOFT, DEEP_T + SOFT, ndl)
    if soft is not None and soft.any():
        # skin: the cel terminator is piecewise-linear across triangles; a small screen-space blur of the band
        # fields removes the polygonal stair-step on big close-up faces without touching crisp cloth bands
        sig = max(1.0, 1.1 * ss)
        k = soft.astype(np.float32)
        for b in (b1, b2):
            bb = ndimage.gaussian_filter(b * k, sigma=sig)
            kk = ndimage.gaussian_filter(k, sigma=sig)
            b[:] = np.where(soft, bb / np.maximum(kk, 1e-6), b)
    if shadow is not None:
        # cast shadow: the lit band (and the specular / hair highlight) only exist where the shadow map sees the key light
        b1 = b1 * shadow
    b1, b2 = b1[..., None], b2[..., None]
    out = col * DEEP_TINT
    tmp = col * SHADE_TINT
    tmp *= (1 - b1)
    tmp += col * b1
    out *= (1 - b2)
    out += tmp * b2
    del tmp
    # hard anime specular: one painted gloss shape, stretched vertically (a streak, not a white dot), tinted by the surface
    nvh = nv * np.array([1.0, 0.55, 1.0], np.float32)
    nvh = nvh / np.maximum(np.linalg.norm(nvh, axis=-1, keepdims=True), 1e-9)
    sp = np.clip(nvh @ HALF, 0, 1)
    g = np.clip((gloss - 0.15) / 0.6, 0, 1)
    hard = (_smooth(0.955, 0.975, sp) * g * (ndl > 0))[..., None]
    if shadow is not None:
        hard = hard * shadow[..., None]
    out = out * (1 - 0.80 * hard) + (col * 0.40 + 0.55) * 0.80 * hard
    del nvh, sp, g, hard, ndl
    # hair highlight band: a clean arc on the upper part of the head. Normals are blurred first so bumpy blob hair
    # gives one smooth painted band instead of noisy streaks that follow every tessellation bump.
    nvb = ndimage.gaussian_filter(nv, sigma=(2.5 * ss, 2.5 * ss, 0))
    ring = np.exp(-(((nvb[..., 1] - 0.42) / 0.13) ** 2)) * _smooth(0.25, 0.55, nvb[..., 2]) * (0.4 + 0.6 * b1[..., 0])
    band = (_smooth(0.55, 0.70, ring) * shine)[..., None]
    if shadow is not None:
        band = band * (0.35 + 0.65 * shadow[..., None])
    out = out * (1 - 0.50 * band) + (col * 0.35 + 0.65) * 0.50 * band
    del nvb, ring, band
    # rim light on the lit side, tinted by the surface colour
    rim = (_smooth(0.60, 0.74, 1 - nv[..., 2]) * _smooth(-0.1, 0.35, nv @ RIM_DIR))[..., None]
    out += (col * 0.30 + 0.05) * rim * 0.55
    np.clip(out, 0, 1, out=out)
    return out


def _nb(a, dy, dx, fill):
    """Neighbour lookup a[y+dy, x+dx] with constant padding."""
    pad = ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2)
    p = np.pad(a, pad, constant_values=fill)
    return p[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]


def edge_masks(hit, z, gid, fn, depth_gap, crease_cos=0.74, no_crease=None):
    """Classify edge pixels. Silhouette / depth edges are marked on the FAR side (the line lies outside the nearer form)."""
    zf = np.where(hit, z, 1e9).astype(np.float32)
    sil = np.zeros(hit.shape, bool)
    dep, mat, cre = sil.copy(), sil.copy(), sil.copy()
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        hn, zn, gn = _nb(hit, dy, dx, False), _nb(zf, dy, dx, 1e9), _nb(gid, dy, dx, -1)
        sil |= ~hit & hn
        both = hit & hn
        dz = zf - zn
        dep |= both & (dz > depth_gap)
        flat = both & (np.abs(dz) <= depth_gap)
        mat |= flat & (gid != gn)
        cre |= flat & ((fn * _nb(fn, dy, dx, 0.0)).sum(-1) < crease_cos)
    cre = cre & ~mat
    if no_crease is not None:                       # smooth-shaded (soft=) skin: tessellation creases would only draw noise
        cre &= ~no_crease
    return {"sil": sil, "depth": dep, "mat": mat, "crease": cre}


def ink(img, col, hit, z, gid, fn, extent, ss, out_h, lw=1.0, tone=0.24, no_crease=None):
    """Composite thin weighted outlines onto `img` (supersampled float32 HxWx3). `col` is the shaded surface colour: the line
    colour is a dark version of the nearest surface colour, never flat black. `extent` = scene size in metres."""
    if lw <= 0:
        return img
    masks = edge_masks(hit, z, gid, fn, depth_gap=max(0.012, 0.014 * extent), no_crease=no_crease)
    unit = lw * max(out_h / 900.0, 0.85) * ss               # supersampled pixels per nominal 1 px line
    cov = np.zeros(hit.shape, np.float32)
    for k, m in masks.items():
        if not m.any():
            continue
        radius = WEIGHTS[k] * unit * (1.0 if k in ("sil", "depth") else 0.5)
        near = ndimage.distance_transform_edt(~m)
        cov = np.maximum(cov, np.clip(radius - near + 0.5, 0, 1).astype(np.float32))
    if not cov.any():
        return img
    idx = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
    inkc = col[idx[0], idx[1]]                                 # background ink pixels borrow the colour of the form they outline
    inkc *= tone
    inkc += np.array([0.020, 0.008, 0.035], np.float32)
    cov3 = cov[..., None]
    img *= (1 - cov3)
    img += inkc * cov3
    return img
