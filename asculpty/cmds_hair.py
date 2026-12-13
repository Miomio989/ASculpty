"""Commands: `lock` (tapered curved hair lock / braid / tail as SDF capsules) and `face` (anime face paint from generator landmarks)."""
import numpy as np

from . import blob as blobmod
from .args import Args, fail
from .session import command


def _spline(pts, n):
    """n+1 points along a natural cubic spline through `pts` (chord-length parameter); 2 points -> a straight line."""
    from scipy.interpolate import CubicSpline
    pts = np.asarray(pts, float)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if d[-1] <= 1e-9:
        fail("lock: all points coincide")
    t = np.linspace(0.0, d[-1], n + 1)
    if len(pts) == 2:
        return pts[0] + (pts[1] - pts[0]) * (t / d[-1])[:, None]
    return CubicSpline(d, pts, bc_type="natural")(t)


@command("lock")
def cmd_lock(ctx, a):
    """lock BLOB pts="x,y,z x,y,z ..." r=r0,r1,.. [k=0.008 seg=10 sym=x tag=hair op=add w=0 axis=x|y|z]: a smooth tapered lock swept along a spline (w>0 = flat ribbon),
    added to a blob as a chain of capsules (radii are interpolated along its length). Hair locks, bangs, braids, tails, tentacles."""
    name = a.pos.pop(0) if a.pos else fail('lock BLOB pts="x,y,z x,y,z ..." r=r0,r1,.. [k= seg= sym=x tag= op=]')
    B = ctx.scene.blobs
    if name not in B:
        fail(f"no blob '{name}' (blobs: {' '.join(B) or 'none'}); create it with `blob new {name}`")
    raw = a.str("pts")
    if not raw:
        fail('lock needs pts="x,y,z x,y,z ..." (>= 2 points)')
    try:
        pts = np.array([[float(v) for v in t.split(",")] for t in raw.split()])
    except ValueError:
        fail('lock pts must look like "x,y,z x,y,z ..."')
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        fail("lock pts need >= 2 points as x,y,z")
    radii = np.asarray(a.vec("r", 0, None, False), float)
    seg, k, tag, op = max(2, a.int("seg", 10)), a.num("k", 0.008), a.str("tag", "hair"), a.enum("op", ("add", "sub"), "add")
    w, wax = a.num("w", 0.0), a.enum("axis", ("x", "y", "z"), "x")
    path = _spline(pts, seg)
    rr = np.interp(np.linspace(0, 1, seg + 1), np.linspace(0, 1, len(radii)), radii) if len(radii) > 1 else np.full(seg + 1, radii[0])
    sym = a.str("sym") == "x"
    # w>0 sweeps a flat ribbon: a centre chain plus two side chains offset along `axis`, so a lock reads as a
    # tapered strand of hair (wide and thin) instead of a round tube. Tips keep a rounded floor radius.
    av = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[wax]
    chains = [(0.0, 1.0)] if w <= 0 else [(-w, 0.72), (0.0, 1.0), (w, 0.72)]
    added = 0
    for off, rs in chains:
        pp = path + av * (off * rr)[:, None]
        for i in range(seg):
            # only the root capsule blends into the scalp; inner joints stay (almost) hard so smooth-union bulges cannot ripple the lock
            n = {"t": "capsule", "op": op, "k": float(k if i == 0 else min(k, 0.002)), "tag": tag, "a": pp[i].tolist(), "b": pp[i + 1].tolist(),
                 "ra": float(rr[i] * rs), "rb": float(rr[i + 1] * rs)}
            if sym:
                n["sym"] = "x"
            blobmod.validate(n)
            B[name]["nodes"].append(n)
            added += 1
    ctx.say(f"lock -> blob {name}: +{added} capsules ({len(B[name]['nodes'])} nodes), length {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.3f} m" + (f", ribbon w={w}" if w > 0 else ""))


def _frames(path, side):
    """Orthonormal (T, W, D) frame per path point: T tangent, W the braid's width direction (closest to `side`), D = T x W (depth)."""
    T = np.gradient(path, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    W = side[None, :] - (T @ side)[:, None] * T
    bad = np.linalg.norm(W, axis=1) < 1e-6                       # tangent parallel to `side`: fall back to another axis
    if bad.any():
        alt = np.array([0.0, 0.0, 1.0]) if abs(side[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        W[bad] = alt[None, :] - (T[bad] @ alt)[:, None] * T[bad]
    W /= np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    return T, W, np.cross(T, W)


@command("braid")
def cmd_braid(ctx, a):
    """braid BLOB pts="x,y,z x,y,z ..." r=half_width0,half_width1,.. [pitch=0.045 strands=3 flat=0.8 mode=links|plait|rope side=1,0,0 k=0.0035 seg=0 tag=hair sym=x]:
    a plaited braid swept along a spline, as capsule chains on a blob (it fuses into the head blob = one watertight surface). `links` (default) stacks slanted leaf-shaped
    links that alternate side and depth: the chunky, readable cartoon plait; `plait` interlaces thin capsule strands over/under; `rope` twists
    them as a helix. `r` is the braid's half width (tapers along it), `pitch` the length of one
    full weave period, `flat` the depth/width ratio, `side` the direction the braid is widest in (the plane the strands swing in)."""
    name = a.pos.pop(0) if a.pos else fail('braid BLOB pts="x,y,z x,y,z ..." r=r0,r1,.. [pitch= strands= flat= mode= side= k= tag= sym=x]')
    B = ctx.scene.blobs
    if name not in B:
        fail(f"no blob '{name}' (blobs: {' '.join(B) or 'none'}); create it with `blob new {name}`")
    raw = a.str("pts")
    try:
        pts = np.array([[float(v) for v in t.split(",")] for t in (raw or "").split()])
    except ValueError:
        fail('braid pts must look like "x,y,z x,y,z ..."')
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        fail('braid needs pts="x,y,z x,y,z ..." (>= 2 points)')
    radii = np.asarray(a.vec("r", 0, None, False), float)
    pitch, ns, flat = a.num("pitch", 0.045), max(2, a.int("strands", 3)), a.num("flat", 0.8)
    mode, k, tag = a.enum("mode", ("links", "plait", "rope"), "links"), a.num("k", 0.0035), a.str("tag", "hair")
    side = np.asarray(a.vec("side", 3, [1.0, 0.0, 0.0]), float)
    if pitch <= 1e-4 or np.linalg.norm(side) < 1e-9:
        fail("braid: pitch must be > 0 and side a non-zero vector")
    side = side / np.linalg.norm(side)
    pre = _spline(pts, 64)
    length = float(np.linalg.norm(np.diff(pre, axis=0), axis=1).sum())
    seg = a.int("seg", 0) or int(np.clip(np.ceil(length / pitch * 10), 12, 400))              # ~10 stations per weave period
    path = _spline(pts, seg)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    R = np.interp(np.linspace(0, 1, seg + 1), np.linspace(0, 1, len(radii)), radii) if len(radii) > 1 else np.full(seg + 1, radii[0])
    T, W, D = _frames(path, side)
    sym = a.str("sym") == "x"
    amp, rs = 0.45 * R, 0.55 * R                                                            # strand swing and strand radius: width = amp + rs = R
    added = 0

    def put(p0, p1, r0, r1, kk):
        nonlocal added
        n = {"t": "capsule", "op": "add", "k": float(kk), "tag": tag, "a": p0.tolist(), "b": p1.tolist(), "ra": float(r0), "rb": float(r1)}
        if sym:
            n["sym"] = "x"
        blobmod.validate(n)
        B[name]["nodes"].append(n)
        added += 1
    for j in range(seg):                                                                    # the core keeps the weave from showing daylight
        put(path[j], path[j + 1], (0.68 if mode == "links" else 0.40) * R[j], (0.68 if mode == "links" else 0.40) * R[j + 1], k if j == 0 else 0.002)
    if mode == "links":
        # one leaf-shaped ellipsoid every half period, alternating left/right and front/back, slanted towards the centre line: V-shaped imbrication
        alpha = np.radians(a.num("slant", 48.0))
        nl = max(2, int(np.floor(arc[-1] / (pitch / 2))))
        for m in range(nl + 1):
            sj = min(m * pitch / 2 + pitch / 4, arc[-1])
            j = int(np.clip(np.searchsorted(arc, sj), 0, seg))
            sg = 1.0 if m % 2 == 0 else -1.0
            Rj = R[j]
            c = path[j] + W[j] * (sg * 0.25 * Rj) + D[j] * (flat * 0.30 * Rj * (1.0 if (m // 2) % 2 == 0 else -1.0) * sg)
            u = np.cos(alpha) * T[j] - sg * np.sin(alpha) * W[j]
            u /= np.linalg.norm(u)
            v = np.cross(D[j], u)
            v /= np.linalg.norm(v)
            ax = np.array([u, v, np.cross(u, v)])
            n = {"t": "ell", "op": "add", "k": float(min(k, 0.003)), "tag": tag, "c": c.tolist(), "r": [float(0.52 * pitch * (Rj / R[0]) ** 0.6 + 0.30 * Rj), float(0.56 * Rj), float(0.62 * Rj * flat + 0.2 * Rj)], "ax": ax.tolist()}
            if sym:
                n["sym"] = "x"
            blobmod.validate(n)
            B[name]["nodes"].append(n)
            added += 1
    th0 = 2 * np.pi * arc / pitch
    for i in range(ns if mode != "links" else 0):
        th = th0 + 2 * np.pi * i / ns
        dep = np.cos(th) if mode == "rope" else np.sin(2 * th)
        c = path + W * (amp * np.sin(th))[:, None] + D * (amp * flat * dep)[:, None]
        for j in range(seg):
            put(c[j], c[j + 1], rs[j], rs[j + 1], k if j == 0 else min(k, 0.0025))
    ctx.say(f"braid -> blob {name}: +{added} capsules ({len(B[name]['nodes'])} nodes), {ns} strands, {mode}, length {length:.3f} m, {length / pitch:.1f} weave periods")


def _stroke(ctx, name, on, pts, r, mat, sym=True, lift=0.0006, replace=True):
    from .cmds_garment import cmd_stroke
    toks = ["stroke", f"name={name}", f"on={','.join(on)}", "pts=" + " ".join(f"{x:.5f},{y:.5f}" for x, y in pts),
            "r=" + ",".join(f"{v:.5f}" for v in r), f"mat={mat}", f"lift={lift}", f"replace={int(replace)}"]
    if sym:
        toks.append("sym=x")
    cmd_stroke(ctx, Args(toks))


@command("face")
def cmd_face(ctx, a):
    """face BODY [eyes=OBJ lashw=1 browh=1 smile=1 blush=1 replace=1 lash=MAT brow=MAT mouth=MAT blushmat=MAT nose=MAT]: anime face paint placed from the
    generator's own eye landmarks (never hand-guessed coordinates): upper lid line with outer flick, soft lower lid, brows, tiny nose
    tick, small mouth, blush hatching. Strokes are projected onto BODY and its eyeballs (default BODY_eyes)."""
    body = a.pos.pop(0) if a.pos else fail("face BODY   (a body made by `gen human`)")
    fc = ctx.scene.blobs.get(body, {}).get("face")
    if not fc:
        fail(f"face: '{body}' has no face landmarks (use a body made by `gen human`)")
    eyes = a.str("eyes", f"{body}_eyes")
    on = [body] + ([eyes] if eyes in ctx.scene.objs else [])
    ex, ey, er, chin, hs = fc["ex"], fc["ey"], fc["er"], fc["chin"], fc["hs"]
    lw, bh, sm = a.num("lashw", 1.0), a.num("browh", 1.0), a.num("smile", 1.0)
    rep = a.bool("replace", True)
    mats = {"lash": a.str("lash", "lash"), "brow": a.str("brow", "brow"), "mouth": a.str("mouth", "mouth"), "blush": a.str("blushmat", "blush"),
            "nose": a.str("nose", "nose")}
    for key, col in (("lash", "#2a2028"), ("brow", "#8a6a3a"), ("mouth", "#c76b78"), ("blush", "#f7b6bc"), ("nose", "#d9948c")):
        if mats[key] not in ctx.scene.mats:
            ctx.material(mats[key], color=_col(col))
    # upper lid: an arc hugging the eyeball (inner corner -> top -> outer corner), thick at the top, ending in a thin outward flick
    if fc.get("style") == "real":                      # realistic paint: thin lash line, straighter brows, a mouth line, no blush
        R = 1.02 * er
        lid = [(ex + R * np.cos(t), ey + 0.86 * R * np.sin(t)) for t in np.radians([208, 180, 152, 124, 96, 68, 40, 12])]
        lr = np.array([0.05, 0.10, 0.15, 0.18, 0.17, 0.13, 0.08, 0.03]) * er * lw
        _stroke(ctx, "face_lash", on, lid, lr, mats["lash"], lift=0.0012, replace=rep)
        low = [(ex + 1.00 * er * np.cos(t), ey + 0.94 * er * np.sin(t)) for t in np.radians([238, 268, 300, 330])]
        _stroke(ctx, "face_lower", on, low, [0.005 * er * lw] * 4, mats["lash"], replace=rep)
        brow = [(ex - 0.62 * er, ey + 1.78 * er * bh), (ex + 0.30 * er, ey + 1.94 * er * bh), (ex + 1.22 * er, ey + 1.74 * er * bh)]
        _stroke(ctx, "face_brow", on, brow, np.array([0.035, 0.075, 0.035]) * er, mats["brow"], replace=rep)
        ny = chin + 0.054 * hs
        _stroke(ctx, "face_nose", on, [(-0.0035 * hs, ny + 0.0012 * hs), (0.0, ny - 0.0016 * hs), (0.0035 * hs, ny + 0.0004 * hs)],
                [0.0003 * hs, 0.0005 * hs, 0.0003 * hs], mats["nose"], sym=False, lift=0.0003, replace=rep)
        my = chin + 0.0295 * hs
        _stroke(ctx, "face_mouth", on, [(-0.021 * hs, my + 0.0012 * hs * sm), (-0.008 * hs, my - 0.0010 * hs * sm),
                                        (0.008 * hs, my - 0.0010 * hs * sm), (0.021 * hs, my + 0.0012 * hs * sm)],
                [0.00035 * hs, 0.0006 * hs, 0.0006 * hs, 0.00035 * hs], mats["mouth"], sym=False, lift=0.0003, replace=rep)
        ctx.say(f"face: realistic lid/brow/nose/mouth strokes placed from eye landmarks (eye r={er * 1000:.1f} mm at x=±{ex:.3f}, y={ey:.3f})")
        return
    R = 1.07 * er
    ang = np.radians([200, 170, 140, 110, 80, 50, 24, 6])
    lid = [(ex + R * np.cos(t), ey + 0.94 * R * np.sin(t) - 0.02 * er) for t in ang]
    lid += [(ex + 1.30 * er, ey + 0.10 * er), (ex + 1.55 * er, ey + 0.26 * er)]
    lr = np.array([0.06, 0.13, 0.19, 0.22, 0.21, 0.17, 0.12, 0.07, 0.04, 0.02]) * er * lw
    _stroke(ctx, "face_lash", on, lid, lr, mats["lash"], lift=0.0016, replace=rep)
    low = [(ex + 0.98 * er * np.cos(t), ey + 0.94 * er * np.sin(t)) for t in np.radians([235, 262, 290, 318, 340])]
    _stroke(ctx, "face_lower", on, low, [0.008 * er * lw] * 5, mats["lash"], replace=rep)
    brow = [(ex - 0.50 * er, ey + 1.86 * er * bh), (ex + 0.35 * er, ey + 2.06 * er * bh), (ex + 1.28 * er, ey + 1.82 * er * bh)]
    _stroke(ctx, "face_brow", on, brow, np.array([0.03, 0.06, 0.03]) * er, mats["brow"], replace=rep)
    ny = chin + 0.052 * hs
    _stroke(ctx, "face_nose", on, [(-0.0045 * hs, ny + 0.0016 * hs), (0.0, ny - 0.0018 * hs), (0.0045 * hs, ny + 0.0006 * hs)], [0.0004 * hs, 0.0006 * hs, 0.0004 * hs],
            mats["nose"], sym=False, lift=0.0004, replace=rep)
    my = chin + 0.0295 * hs
    _stroke(ctx, "face_mouth", on, [(-0.013 * hs, my + 0.0018 * hs * sm), (0.0, my - 0.0014 * hs * sm), (0.013 * hs, my + 0.0018 * hs * sm)],
            [0.0005 * hs, 0.0007 * hs, 0.0005 * hs], mats["mouth"], sym=False, lift=0.0004, replace=rep)
    if a.bool("blush", True):
        for i in range(3):
            x0 = ex - 0.45 * er + i * 0.55 * er
            _stroke(ctx, f"face_blush{i}", on, [(x0, ey - 1.50 * er), (x0 - 0.12 * er, ey - 1.80 * er)], [0.018 * er, 0.018 * er], mats["blush"], lift=0.0004, replace=rep)
    ctx.say(f"face: lid/brow/nose/mouth/blush strokes placed from eye landmarks (eye r={er * 1000:.1f} mm at x=\u00b1{ex:.3f}, y={ey:.3f})")


def _col(hexs):
    from .ctx import parse_color
    return parse_color(hexs)
