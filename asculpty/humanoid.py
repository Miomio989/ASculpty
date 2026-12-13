"""Procedural humanoid generator: anatomical table -> SDF blob nodes + skeleton + region->bone map.

Built facing +Z with its left at +X; `face_minus_z` then rotates it to the repo convention (faces -Z, left side is -X). Limbs, torso and head are
smooth-blended into ONE surface by `blob.build` (no detached limbs); eyeballs are separate meshes, as in games.
The table below is a 1.75 m reference adult (metres). Styles rescale it with deliberate artistic exaggeration.
"""
import numpy as np

STYLES = {
    # heads: body height in heads | headmul: head size | width: body width | wexp: how strongly width follows height
    # limb: limb thickness | neck | hipmul: leg length | arm: arm length | foot | eye: eyeball radius (m at head scale 1)
    "real": dict(heads=7.3, headmul=1.00, width=1.00, wexp=1.0, limb=1.00, neck=1.00, hipmul=1.00, arm=1.00, foot=1.00, eye=0.0125),
    "anime": dict(heads=5.9, headmul=1.00, width=0.92, wexp=1.0, limb=0.95, neck=0.88, hipmul=1.07, arm=0.98, foot=1.05, eye=0.0205),
    # toon: semi-realistic cartoon (Clash of Clans / Zynga register): realistic face construction, big head, big expressive eyes, chunky readable limbs
    "toon": dict(heads=5.9, headmul=1.00, width=0.98, wexp=1.0, limb=1.04, neck=0.90, hipmul=1.03, arm=0.97, foot=1.02, eye=0.0206),
    "semi": dict(heads=6.6, headmul=1.00, width=1.00, wexp=1.0, limb=1.0, neck=0.95, hipmul=1.0, arm=1.0, foot=1.0, eye=0.0165),
    "chibi": dict(heads=3.0, headmul=1.00, width=1.10, wexp=0.5, limb=1.45, neck=0.55, hipmul=1.00, arm=0.85, foot=1.25, eye=0.024),
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def face_minus_z(ch):
    """Rotate a generated character 180 deg about Y: it then faces -Z (the repo convention) and its left side is -X."""
    D = np.diag([-1.0, 1.0, -1.0])
    nodes = []
    for n in ch["nodes"]:
        n = dict(n)
        for k in ("c", "a", "b"):
            if k in n:
                n[k] = (D @ np.asarray(n[k], float)).tolist()
        if n.get("ax") is not None:
            n["ax"] = (np.asarray(n["ax"], float) @ D).tolist()
        nodes.append(n)
    ch = dict(ch, nodes=nodes, positions=(np.asarray(ch["positions"]) @ D).tolist())
    ch["eyes"] = dict(ch["eyes"], center=(D @ np.asarray(ch["eyes"]["center"], float)).tolist())
    return ch


def human(height=1.75, style="real", sex="n", build=0.5, fingers=True, pose="apose", armangle=None, ears="round", beard=0.0):
    """Return dict(nodes, names, parents, positions, slot_bone, eyes, landmarks, style)."""
    st = STYLES[style]
    H = float(height)
    hh = H / st["heads"] * st["headmul"]            # head height
    hs = hh / 0.23                                  # head scale vs the reference head
    chin = H - hh
    sv = chin / 1.52                                # vertical scale of the body table
    sw = (sv ** st["wexp"]) * st["width"]           # horizontal scale
    bw = 0.85 + 0.35 * build                        # body mass
    fem, mal = sex == "f", sex == "m"
    L = st["limb"]
    def Y(y):
        return y * sv
    def X(x):
        return x * sw
    nodes = []

    def add(t, tag, k, sym=None, op="add", **kw):
        n = dict(t=t, op=op, k=float(k), tag=tag, **kw)
        if sym:
            n["sym"] = "x"
        nodes.append(n)

    def P(*v):
        return [float(x) for x in v]
    anime, chibi, toon = style == "anime", style == "chibi", style == "toon"
    semi = style == "semi"

    def HY(v):                                      # height above the chin, in head-scale units
        return chin + v * hs
    # ---------------- head: cranium, brow, cheeks, nose, lips, jaw, ears ----------------
    eye_y = HY(0.110 if anime else 0.100 if toon else 0.108 if semi else 0.118)
    eye_x, eye_r = 0.034 * hs * (1.22 if anime else 1.15 if style != "real" else 1.0), st["eye"] * hs
    eye_z = (0.064 if style == "anime" else 0.086) * hs
    if style == "real":
        eye_x, eye_r, eye_z = 0.030 * hs, 0.0118 * hs, 0.088 * hs
    elif semi:
        eye_x, eye_r, eye_z = 0.030 * hs, st["eye"] * hs, 0.084 * hs
    if anime:
        # anime face: tall soft cranium, narrow V-line jaw, small pointed chin, round cheeks, tiny nose and mouth, big eyes seated flush
        add("ell", "head", 0.026 * hs, c=P(0, HY(0.144), -0.012 * hs), r=P(0.080 * hs, 0.094 * hs, 0.096 * hs))              # cranium
        add("ell", "head", 0.034 * hs, c=P(0, HY(0.092), 0.024 * hs), r=P(0.060 * hs, 0.080 * hs, 0.060 * hs))              # face mass: narrow and soft
        add("ell", "head", 0.020 * hs, c=P(0, HY(0.172), 0.036 * hs), r=P(0.060 * hs, 0.040 * hs, 0.058 * hs))              # forehead
        add("sphere", "head", 0.026 * hs, c=P(0.033 * hs, HY(0.062), 0.042 * hs), r=0.026 * hs, sym=True)                   # soft cheeks
        add("capsule", "head", 0.030 * hs, a=P(0.052 * hs, HY(0.098), 0.002 * hs), b=P(0.014 * hs, HY(0.030), 0.050 * hs), ra=0.022 * hs, rb=0.013 * hs, sym=True)   # V-line jaw
        add("sphere", "head", 0.016 * hs, c=P(0, HY(0.026), 0.052 * hs), r=0.013 * hs)                                      # small pointed chin
        add("capsule", "head", 0.012 * hs, a=P(0, eye_y - 0.010 * hs, 0.080 * hs), b=P(0, HY(0.060), 0.092 * hs), ra=0.0045 * hs, rb=0.007 * hs)   # faint bridge
        add("sphere", "head", 0.008 * hs, c=P(0, HY(0.056), 0.096 * hs), r=0.0070 * hs)                                      # nose tip (a small button)
        add("ell", "head", 0.009 * hs, c=P(0, HY(0.0295), 0.078 * hs), r=P(0.013 * hs, 0.0065 * hs, 0.012 * hs))             # mouth bump
        add("ell", "head", 0.008 * hs, c=P(0.078 * hs, eye_y - 0.004 * hs, -0.018 * hs), r=P(0.010 * hs, 0.028 * hs, 0.018 * hs), sym=True)   # ears
        add("ell", "head", 0.008 * hs, op="sub", c=P(eye_x, eye_y, eye_z + 0.004 * hs), r=P(eye_r * 1.14, eye_r * 1.00, eye_r * 1.25), sym=True)   # tall anime sockets: the lid line is painted on the rim
    else:
        add("ell", "head", 0.022 * hs, c=P(0, HY(0.140), (-0.014 if style != "real" else -0.010) * hs), r=P((0.077 if style != "real" else 0.082) * hs, (0.093 if style != "real" else 0.094) * hs, (0.101 if style != "real" else 0.100) * hs))   # cranium (deeper at the back)
        add("ell", "head", 0.030 * hs, c=P(0, HY(0.092), (0.026 if style != "real" else 0.022) * hs), r=P((0.075 if toon else 0.072 if semi else 0.068 if style != "real" else 0.072) * hs, (0.096 if toon else 0.093 if semi else 0.092 if style != "real" else 0.090) * hs, (0.084 if toon else 0.080 if semi else 0.078 if style != "real" else 0.076) * hs))   # face mass
        if toon or semi:                             # cartoon face: full soft cheeks and a rounder jaw so the lower face carries the big eyes
            add("sphere", "head", 0.030 * hs, c=P(0.044 * hs, HY(0.058), 0.052 * hs), r=0.034 * hs, sym=True)
            add("sphere", "head", 0.026 * hs, c=P(0.028 * hs, HY(0.026), 0.058 * hs), r=0.030 * hs, sym=True)
        add("ell", "head", 0.020 * hs, c=P(0, HY(0.168), 0.040 * hs), r=P((0.060 if style != "real" else 0.062) * hs, (0.040 if style != "real" else 0.038) * hs, (0.060 if style != "real" else 0.058) * hs))   # forehead
        add("sphere", "head", 0.022 * hs, c=P(0, HY(0.040), (0.054 if style != "real" else 0.052) * hs), r=(0.040 if toon else 0.036 if style != "real" else 0.037) * hs)   # chin
        add("sphere", "head", 0.030 * hs, c=P((0.046 if style != "real" else 0.043) * hs, HY(0.062), (0.0 if style != "real" else 0.006) * hs), r=(0.041 if style != "real" else 0.038) * hs, sym=True)   # jaw angles
        add("sphere", "head", 0.020 * hs, c=P((0.050 if style != "real" else 0.048) * hs, eye_y - 0.024 * hs, (0.060 if style != "real" else 0.058) * hs), r=0.024 * hs, sym=True)   # cheekbones
        brow = 0.6 if anime else 0.8 if chibi or toon else 1.0
        add("ell", "head", 0.012 * hs, c=P(0.030 * hs, eye_y + (0.030 if style != "real" else 0.026) * hs, (0.066 if style != "real" else 0.062) * hs), r=P(0.032 * hs, (0.0085 if style != "real" else 0.0075) * hs * brow, (0.022 if style != "real" else 0.020) * hs), sym=True)   # brow ridge
        nose = 0.7 if anime else 0.5 if chibi else 0.86 if toon else 1.0
        if style == "real":                           # narrower bridge / tip / alae: a nose, not a blob
            add("capsule", "head", 0.014 * hs, a=P(0, eye_y - 0.004 * hs, 0.078 * hs), b=P(0, HY(0.060), 0.092 * hs + 0.004 * hs), ra=0.0070 * hs, rb=0.0100 * hs)
            add("sphere", "head", 0.010 * hs, c=P(0, HY(0.054), 0.096 * hs + 0.005 * hs), r=0.0100 * hs)
            add("sphere", "head", 0.008 * hs, c=P(0.0150 * hs, HY(0.052), 0.086 * hs), r=0.0080 * hs, sym=True)
        else:
            add("capsule", "head", 0.014 * hs, a=P(0, eye_y - 0.004 * hs, 0.080 * hs), b=P(0, HY(0.060), 0.094 * hs + 0.004 * hs * nose), ra=0.010 * hs * nose, rb=0.015 * hs * nose)   # bridge
            add("sphere", "head", 0.010 * hs, c=P(0, HY(0.054), 0.099 * hs + 0.005 * hs * nose), r=0.0125 * hs * nose)          # tip
            add("sphere", "head", 0.008 * hs, c=P(0.0175 * hs, HY(0.052), 0.088 * hs), r=0.0105 * hs * nose, sym=True)         # nostril wings
        if style == "real":                           # lips: two flat mounds, the mouth line is painted by `face`
            add("ell", "head", 0.008 * hs, c=P(0, HY(0.0345), 0.092 * hs), r=P(0.023 * hs, 0.0060 * hs, 0.010 * hs))             # upper lip
            add("ell", "head", 0.008 * hs, c=P(0, HY(0.0205), 0.091 * hs), r=P(0.020 * hs, 0.0080 * hs, 0.011 * hs))            # lower lip
        else:
            add("ell", "head", 0.008 * hs, c=P(0, HY(0.0345), 0.093 * hs), r=P(0.026 * hs, 0.0090 * hs, 0.015 * hs))             # upper lip
            add("ell", "head", 0.008 * hs, c=P(0, HY(0.0205), 0.091 * hs), r=P(0.023 * hs, 0.0105 * hs, 0.0155 * hs))            # lower lip
        ear = 0.8 if chibi else 1.0
        add("ell", "head", 0.008 * hs, c=P(0.082 * hs, eye_y - 0.008 * hs, -0.020 * hs), r=P(0.0135 * hs * ear, 0.036 * hs * ear, 0.023 * hs * ear), sym=True)   # ears
        add("sphere", "head", 0.006 * hs, c=P(0.083 * hs, eye_y - 0.040 * hs, -0.014 * hs), r=0.0095 * hs * ear, sym=True)  # lobes
        add("ell", "head", 0.008 * hs, op="sub", c=P(eye_x, eye_y, eye_z + 0.004 * hs), r=P(eye_r * (1.18 if style == "real" else 1.32), eye_r * (1.04 if style == "real" else 1.02), eye_r * (1.00 if style == "real" else 1.25)), sym=True)   # almond sockets (lids = their rims)
        if style == "real":
            # a soft upper-lid fold above the eye (the lid line itself is painted by `face`): the eyeball is a shallow dome,
            # so the eye reads as an eye instead of a ball in a carved crater
            add("ell", "head", 0.010 * hs, c=P(eye_x * 0.98, eye_y + 0.95 * eye_r, eye_z + 0.30 * eye_r), r=P(1.15 * eye_r, 0.35 * eye_r, 0.40 * eye_r), sym=True)
    if beard > 0 and style == "real":                 # short boxed beard as its own region on the same watertight head (tag -> material slot)
        b = float(np.clip(beard, 0.0, 1.0))
        add("ell", "beard", 0.012 * hs, c=P(0, HY(0.026), 0.056 * hs), r=P((0.040 + 0.010 * b) * hs, (0.026 + 0.008 * b) * hs, 0.030 * hs))          # chin mass
        add("ell", "beard", 0.012 * hs, c=P(0.038 * hs, HY(0.048), 0.036 * hs), r=P(0.020 * hs, (0.026 + 0.006 * b) * hs, (0.036 + 0.006 * b) * hs), sym=True)   # jaw sides
        add("ell", "beard", 0.010 * hs, c=P(0.016 * hs, HY(0.0405), 0.079 * hs), r=P(0.019 * hs, 0.0075 * hs, 0.013 * hs), sym=True)              # moustache
    if ears == "pointed":                            # elf ears: a tapering tip swept up and back, blended onto the ear base
        add("capsule", "head", 0.010 * hs, a=P(0.076 * hs, eye_y - 0.012 * hs, -0.010 * hs), b=P((0.122 if toon else 0.125) * hs, eye_y + (0.052 if toon else 0.050) * hs, (-0.046 if toon else -0.050) * hs), ra=(0.023 if toon else 0.017) * hs, rb=0.004 * hs, sym=True)
    # ---------------- neck / shoulder girdle / torso ----------------
    neck_top, neck_bot = chin + 0.035 * hs, min(Y(1.475 if anime else 1.43), chin - 0.01)   # anime: shorter neck (no giraffe)
    nr = 0.054 * sw * st["neck"] * bw ** 0.4 * (0.92 if fem else 1) * (1.05 if anime else 1)
    add("capsule", "neck", 0.025 * hs, a=P(0, neck_top, -0.020 * hs), b=P(0, neck_bot, -0.012), ra=nr * 0.95, rb=nr * 1.12)
    if not anime:
        add("capsule", "neck", 0.012 * hs, a=P(0.020 * hs, HY(0.050), 0.0), b=P(0.020 * hs, neck_bot - 0.01, 0.040 * hs), ra=0.011 * hs, rb=0.014 * hs, sym=True)   # sternocleidomastoid
    shx = X(0.190) * (0.93 if fem else 1.06 if mal else 1.0)
    cw = X(0.160) * (0.93 if fem else 1.05 if mal else 1.0) * bw ** 0.5
    add("capsule", "chest", 0.045 * hs, a=P(0.025 * hs, neck_bot + 0.03, -0.028 * hs), b=P(shx * 0.90, Y(1.385), -0.012 * hs), ra=nr * 0.62, rb=0.040 * sw, sym=True)   # trapezius slope
    add("ell", "chest", 0.080 * hs, c=P(0, Y(1.275), 0.0), r=P(cw, Y(0.170), X(0.115) * (0.9 + 0.2 * build) * (0.88 if anime else 1.0)))                               # ribcage
    add("ell", "chest", 0.060 * hs, c=P(0, Y(1.360), -0.004), r=P(shx * 0.98, Y(0.065), X(0.092)))                                           # shoulder girdle
    pec = 1.0 if mal else 0.75 if not fem else 0.45
    add("ell", "chest", 0.030 * hs, c=P(X(0.078), Y(1.305), X(0.084)), r=P(X(0.076), Y(0.052) * pec ** 0.5, X(0.040) * pec), sym=True)         # pectorals
    if not anime:
        add("capsule", "chest", 0.012 * hs, a=P(0.016 * hs, Y(1.405), X(0.062)), b=P(shx * 0.82, Y(1.397), X(0.044)), ra=0.0105 * sw, rb=0.0105 * sw, sym=True)   # clavicles
    if not anime:
        add("ell", "chest", 0.040 * hs, c=P(X(0.085), Y(1.300), -X(0.080)), r=P(X(0.072), Y(0.075), X(0.034)), sym=True)                          # scapulae
    if fem:
        add("sphere", "chest", 0.04 * hs, c=P(X(0.045), Y(1.25), X(0.085)), r=X(0.052) * (0.9 + 0.3 * build), sym=True)
    add("ell", "abdomen", 0.090 * hs, c=P(0, Y(1.075), X(0.006)), r=P(X(0.132) * ((0.82 if anime else 0.88) if fem else 1) * bw ** 0.5, Y(0.125), X(0.098) * (0.92 + 0.3 * build) * (0.80 if anime else 1.0)))   # waist / belly
    hipy = Y(0.90 * st["hipmul"]) if style != "chibi" else Y(0.90)
    hip_w = X(0.156) * ((1.04 if anime else 1.09) if fem else 0.97 if mal else 1.0) * bw ** 0.5
    add("ell", "pelvis", 0.080 * hs, c=P(0, hipy + Y(0.035), -X(0.004)), r=P(hip_w, Y(0.100), X(0.112)))
    add("sphere", "pelvis", 0.060 * hs, c=P(X(0.082), hipy - Y(0.025), -X(0.064)), r=X(0.070) * bw ** 0.4 * (1.08 if fem else 1), sym=True)    # glutes
    # ---------------- arms: deltoid, biceps, elbow, forearm ----------------
    ang = np.radians({"tpose": 0.0, "apose": 40.0}[pose] if armangle is None else armangle)
    dA = np.array([np.cos(ang), -np.sin(ang), 0.0])
    up = np.array([np.sin(ang), np.cos(ang), 0.0])
    sh = np.array([shx, Y(1.395), 0.0])
    ua, fa = 0.300 * sv * st["arm"], 0.260 * sv * st["arm"]
    elbow, wrist = sh + dA * ua, sh + dA * (ua + fa)
    r0 = 0.0520 * sw * L * bw ** 0.5
    side = np.array([0.0, 0.0, 1.0])
    ax_arm = [dA.tolist(), up.tolist(), side.tolist()]
    add("sphere", "shoulder_l", 0.040 * hs, c=(sh + np.array([0.004, -0.006, 0.0])).tolist(), r=r0 * 1.38, sym=True)                           # deltoid cap
    add("capsule", "arm_l", 0.032 * hs, a=sh.tolist(), b=elbow.tolist(), ra=r0 * 1.12, rb=r0 * 0.86, sym=True)
    if not anime:
        add("ell", "arm_l", 0.030 * hs, c=(sh + dA * ua * 0.42 + side * r0 * 0.10).tolist(), r=P(ua * 0.30, r0 * 1.10, r0 * 1.20), ax=ax_arm, sym=True)   # biceps / triceps
    add("sphere", "arm_l", 0.020 * hs, c=elbow.tolist(), r=r0 * 0.88, sym=True)
    add("capsule", "forearm_l", 0.030 * hs, a=elbow.tolist(), b=wrist.tolist(), ra=r0 * 0.90, rb=r0 * 0.60, sym=True)
    if not anime:
        add("ell", "forearm_l", 0.030 * hs, c=(elbow + dA * fa * 0.24).tolist(), r=P(fa * 0.26, r0 * 0.96, r0 * 1.02), ax=ax_arm, sym=True)        # forearm flexors
    # ---------------- hands: palm + thumb + (4 fingers | mitten) ----------------
    hl = 0.190 * sv * st["arm"] ** 0.5 * (1.2 if style == "chibi" else 1) * (sw / sv if style == "chibi" else 1)
    plen, pw, pt = hl * 0.52, hl * 0.46 * L ** 0.25, hl * 0.18 * L ** 0.25
    add("ell", "hand_l", 0.012 * hs, c=(wrist + dA * plen * 0.50).tolist(), r=P(plen * 0.58, pt, pw * 0.5), ax=ax_arm, sym=True)
    base = wrist + dA * plen * 0.92
    finger_pts = {}
    fr = pw * 0.105 * (1.30 if anime else 1.0)      # anime fingers: chunkier so they survive the marching-cubes grid
    if fingers:
        lens = [0.84, 0.88, 0.82, 0.66] if anime else [1.0, 1.05, 0.97, 0.78]
        for i, name in enumerate(FINGERS[1:]):
            p0 = base + side * pw * ((0.34 - 0.21 * i) if anime else (0.36 - 0.24 * i))
            d, pts = (_unit(dA + side * 0.05 * (1.5 - i)) if anime else dA.copy()), [p0]     # anime: fingers fan out a little
            for j, seg in enumerate((0.26, 0.15, 0.11)):
                d = _unit(d - up * 0.22 * (j + 1) / 3)
                pts.append(pts[-1] + d * hl * seg * lens[i] * 0.95)
            finger_pts[name] = pts
            for j in range(3):
                add("capsule", f"{name}_l", 0.004, a=pts[j].tolist(), b=pts[j + 1].tolist(), ra=fr * (1 - 0.10 * j), rb=fr * (1 - 0.10 * (j + 1)), sym=True)
        t0 = wrist + dA * plen * 0.22 + side * pw * 0.50 - up * pt * 0.2
        td = _unit(dA * 0.85 + side * 0.60 - up * 0.2)
        tp = [t0 + td * hl * f for f in (0.0, 0.14, 0.26, 0.36)]
        finger_pts["thumb"] = tp
        for j in range(3):
            add("capsule", "thumb_l", 0.004, a=tp[j].tolist(), b=tp[j + 1].tolist(), ra=fr * 1.3 * (1 - 0.10 * j), rb=fr * 1.3 * (1 - 0.10 * (j + 1)), sym=True)
    else:
        add("capsule", "hand_l", 0.012 * hs, a=(base + side * pw * 0.04).tolist(), b=(base + dA * hl * 0.36 + side * pw * 0.02 - up * hl * 0.03).tolist(), ra=pw * 0.40, rb=pw * 0.30, sym=True)
        t0 = wrist + dA * plen * 0.20 + side * pw * 0.45
        td = _unit(dA * 0.85 + side * 0.55 - up * 0.1)
        add("capsule", "thumb_l", 0.012 * hs, a=t0.tolist(), b=(t0 + td * hl * 0.38).tolist(), ra=pw * 0.24, rb=pw * 0.15, sym=True)
        finger_pts["thumb"] = [t0, t0 + td * hl * 0.17, t0 + td * hl * 0.34]
    # ---------------- legs / feet: thigh, knee, calf, ankle bones, heel, instep, ball, toes ----------------
    lx = 1.45 if style == "chibi" else 1.0           # chibi legs are spread so the chunky thighs do not fuse
    hp = np.array([X(0.100) * lx, hipy, 0.0])
    kn = np.array([X(0.096) * lx, Y(0.49 * st["hipmul"]) if style != "chibi" else Y(0.49), 0.012])
    ank_y = max(Y(0.085), 0.075)
    an = np.array([X(0.090) * lx, ank_y, -0.006])
    rt = 0.0920 * sw * L ** 0.6 * bw ** 0.5 * (0.95 if fem else 1) * (1.20 if anime else 1.0)
    thigh_len, shin_len = float(np.linalg.norm(kn - hp)), float(np.linalg.norm(an - kn))
    add("capsule", "thigh_l", 0.045 * hs, a=hp.tolist(), b=kn.tolist(), ra=rt, rb=rt * 0.66, sym=True)
    if not anime:
        add("ell", "thigh_l", 0.040 * hs, c=(hp + (kn - hp) * 0.36 + np.array([0, 0, 0.012])).tolist(), r=P(rt * 1.05, thigh_len * 0.32, rt * 1.08), sym=True)   # quadriceps mass
    add("sphere", "thigh_l", 0.020 * hs, c=kn.tolist(), r=rt * 0.66, sym=True)
    cc = kn + (an - kn) * 0.27 + np.array([0, 0, -0.024])
    cs = 0.80 if anime else 1.0                       # anime: a soft calf, not a bodybuilder's
    add("ell", "shin_l", 0.040 * hs, c=cc.tolist(), r=P(rt * 0.62 * cs, shin_len * 0.24 * cs, rt * 0.66 * cs), sym=True)                              # calf
    fs = sw * st["foot"]
    fl = L ** 0.3
    ank_r = min(rt * 0.46, 0.040 * fs * fl)           # chunky (chibi) legs must not end in a ball wider than the foot
    add("capsule", "shin_l", 0.025 * hs, a=kn.tolist(), b=an.tolist(), ra=rt * 0.62, rb=ank_r, sym=True)
    if not anime:
        add("sphere", "shin_l", 0.015 * hs, c=(an + np.array([ank_r * 0.85, 0.0, 0.0])).tolist(), r=ank_r * 0.58, sym=True)                                 # lateral malleolus
    if not anime:
        add("sphere", "shin_l", 0.015 * hs, c=(an + np.array([-ank_r * 0.85, 0.012, 0.0])).tolist(), r=ank_r * 0.54, sym=True)                              # medial malleolus
    heel = np.array([an[0], 0.042, an[2] - 0.035 * fs])
    toe = np.array([an[0] * 1.08, 0.030, an[2] + 0.19 * fs])
    add("sphere", "foot_l", 0.020 * hs, c=an.tolist(), r=ank_r, sym=True)
    add("ell", "foot_l", 0.020 * hs, c=P(an[0], 0.040, an[2] - 0.028 * fs), r=P(0.034 * fs * fl, 0.040, 0.044 * fs), sym=True)                     # heel
    add("capsule", "foot_l", 0.030 * hs, a=P(an[0], 0.062, an[2] + 0.010 * fs), b=P(an[0] * 1.04, 0.030, an[2] + 0.115 * fs), ra=0.036 * fs * fl, rb=0.032 * fs * fl, sym=True)   # instep
    add("ell", "foot_l", 0.020 * hs, c=P(an[0] * 1.05, 0.026, an[2] + 0.125 * fs), r=P(0.047 * fs * fl, 0.026, 0.042 * fs), sym=True)           # ball of the foot
    add("capsule", "foot_l", 0.012 * hs, a=P(an[0] * 1.07, 0.024, an[2] + 0.150 * fs), b=P(an[0] * 1.11, 0.019, an[2] + 0.208 * fs), ra=0.027 * fs * fl, rb=0.019 * fs * fl, sym=True)   # toe box
    add("capsule", "foot_l", 0.008 * hs, a=P(an[0] * 0.93, 0.023, an[2] + 0.158 * fs), b=P(an[0] * 0.93, 0.020, an[2] + 0.224 * fs), ra=0.0155 * fs * fl, rb=0.0125 * fs * fl, sym=True)   # big toe
    # ---------------- skeleton (rest = pose above; rig rotations act about world axes through the joint) ----------------
    J = {}
    def joint(name, parent, p):
        return J.__setitem__(name, (parent, np.asarray(p, float)))
    joint("hips", None, [0, hipy, 0])
    joint("spine", "hips", [0, Y(1.07), 0])
    joint("chest", "spine", [0, Y(1.22), 0])
    joint("neck", "chest", [0, neck_bot, -0.012])
    joint("head", "neck", [0, min(chin + 0.02 * hs, neck_bot + 0.02), -0.012 * hs])
    joint("eye.L", "head", [eye_x, eye_y, eye_z])
    joint("eye.R", "head", [-eye_x, eye_y, eye_z])
    toe_j = (heel + toe) / 2 * 0.25 + toe * 0.75
    toe_j[1] = 0.03
    for sd, sg in (("L", 1), ("R", -1)):
        m = np.array([sg, 1, 1.0])
        joint(f"shoulder.{sd}", "chest", np.array([shx * 0.35, sh[1], 0.0]) * m)
        joint(f"upper_arm.{sd}", f"shoulder.{sd}", sh * m)
        joint(f"forearm.{sd}", f"upper_arm.{sd}", elbow * m)
        joint(f"hand.{sd}", f"forearm.{sd}", wrist * m)
        for fname, pts in finger_pts.items():
            par = f"hand.{sd}"
            for j in range(len(pts) - 1):
                joint(f"{fname}{j + 1}.{sd}", par, pts[j] * m)
                par = f"{fname}{j + 1}.{sd}"
        joint(f"thigh.{sd}", "hips", hp * m)
        joint(f"shin.{sd}", f"thigh.{sd}", kn * m)
        joint(f"foot.{sd}", f"shin.{sd}", an * m)
        joint(f"toe.{sd}", f"foot.{sd}", toe_j * m)
    names = list(J)
    parents = [-1 if J[n][0] is None else names.index(J[n][0]) for n in names]
    slot_bone = {"head": "head", "neck": "neck", "chest": "chest", "abdomen": "spine", "pelvis": "hips"}
    for sd in "LR":
        k = sd.lower()
        slot_bone.update({f"shoulder_{k}": f"upper_arm.{sd}", f"arm_{k}": f"upper_arm.{sd}", f"forearm_{k}": f"forearm.{sd}", f"hand_{k}": f"hand.{sd}",
                          f"thigh_{k}": f"thigh.{sd}", f"shin_{k}": f"shin.{sd}", f"foot_{k}": f"foot.{sd}"})
        for fname in finger_pts:
            slot_bone[f"{fname}_{k}"] = f"{fname}1.{sd}"
    return dict(nodes=nodes, names=names, parents=parents, positions=np.array([J[n][1] for n in names]).tolist(), slot_bone=slot_bone,
                eyes=dict(center=[eye_x, eye_y, eye_z], radius=eye_r),
                landmarks=dict(height=H, head=hh, chin=chin, eye_y=eye_y, shoulder_y=float(sh[1]), hip_y=float(hipy), knee_y=float(kn[1]), ankle_y=float(ank_y)), style=style)
