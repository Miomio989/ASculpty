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
    "anime": dict(heads=7.0, headmul=1.00, width=0.90, wexp=1.0, limb=0.80, neck=0.78, hipmul=1.07, arm=1.02, foot=0.85, eye=0.019),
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


def human(height=1.75, style="real", sex="n", build=0.5, fingers=True, pose="apose"):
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
    # ---------------- head ----------------
    eye_y = chin + 0.118 * hs
    eye_x, eye_r = 0.034 * hs * (1.15 if style != "real" else 1.0), st["eye"] * hs
    eye_z = 0.086 * hs
    add("ell", "head", 0.020 * hs, c=P(0, chin + 0.135 * hs, -0.008 * hs), r=P(0.078 * hs, 0.095 * hs, 0.098 * hs))      # cranium
    add("ell", "head", 0.030 * hs, c=P(0, chin + 0.085 * hs, 0.030 * hs), r=P(0.068 * hs, 0.088 * hs, 0.076 * hs))      # face mass
    add("sphere", "head", 0.025 * hs, c=P(0, chin + 0.040 * hs, 0.052 * hs), r=0.038 * hs)                              # chin
    add("sphere", "head", 0.030 * hs, c=P(0.050 * hs, chin + 0.062 * hs, 0.0), r=0.046 * hs, sym=True)                  # jaw angles
    nose = 0.7 if style == "anime" else 0.5 if style == "chibi" else 1.0
    add("capsule", "head", 0.015 * hs, a=P(0, eye_y - 0.020 * hs, 0.088 * hs), b=P(0, chin + 0.058 * hs, 0.108 * hs + 0.006 * hs * nose), ra=0.010 * hs * nose, rb=0.0145 * hs * nose)
    add("ell", "head", 0.012 * hs, c=P(0.080 * hs, eye_y - 0.004 * hs, -0.012 * hs), r=P(0.009 * hs, 0.034 * hs, 0.021 * hs), sym=True)   # ears
    add("sphere", "head", 0.012 * hs, op="sub", c=P(eye_x, eye_y, eye_z + 0.005 * hs), r=eye_r * 1.18, sym=True)            # sockets (eyeballs sit inside)
    # ---------------- neck / torso ----------------
    Y(1.40)
    neck_top, neck_bot = chin + 0.035 * hs, min(Y(1.43), chin - 0.01)
    nr = 0.050 * sw * st["neck"] * bw ** 0.4 * (0.92 if fem else 1)
    add("capsule", "neck", 0.025 * hs, a=P(0, neck_top, -0.018 * hs), b=P(0, neck_bot, -0.012), ra=nr, rb=nr * 1.1)
    shx = X(0.190) * (0.93 if fem else 1.06 if mal else 1.0)
    cw = X(0.160) * (0.93 if fem else 1.05 if mal else 1.0) * bw ** 0.5
    add("ell", "chest", 0.050 * hs, c=P(0, Y(1.28), 0.0), r=P(cw, Y(0.165), X(0.112) * (0.9 + 0.2 * build)))
    add("ell", "chest", 0.045 * hs, c=P(0, Y(1.385), -0.004), r=P(shx * 1.02, Y(0.060), X(0.088)))                     # trapezius / shoulder girdle
    if fem:
        add("sphere", "chest", 0.04 * hs, c=P(X(0.045), Y(1.25), X(0.085)), r=X(0.052) * (0.9 + 0.3 * build), sym=True)
    add("ell", "abdomen", 0.060 * hs, c=P(0, Y(1.07), X(0.004)), r=P(X(0.136) * (0.88 if fem else 1) * bw ** 0.5, Y(0.115), X(0.098) * (0.92 + 0.3 * build)))
    hipy = Y(0.90 * st["hipmul"]) if style != "chibi" else Y(0.90)
    hip_w = X(0.156) * (1.09 if fem else 0.97 if mal else 1.0) * bw ** 0.5
    add("ell", "pelvis", 0.060 * hs, c=P(0, hipy + Y(0.03), -X(0.005)), r=P(hip_w, Y(0.095), X(0.112)))
    add("sphere", "pelvis", 0.050 * hs, c=P(X(0.082), hipy - Y(0.02), -X(0.062)), r=X(0.066) * bw ** 0.4 * (1.08 if fem else 1), sym=True)   # glutes
    # ---------------- arms ----------------
    ang = np.radians({"tpose": 0.0, "apose": 40.0}[pose])
    dA = np.array([np.cos(ang), -np.sin(ang), 0.0])
    up = np.array([np.sin(ang), np.cos(ang), 0.0])
    sh = np.array([shx, Y(1.395), 0.0])
    ua, fa = 0.300 * sv * st["arm"], 0.260 * sv * st["arm"]
    elbow, wrist = sh + dA * ua, sh + dA * (ua + fa)
    r0 = 0.0455 * sw * L * bw ** 0.5
    add("sphere", "shoulder_l", 0.035 * hs, c=sh.tolist(), r=r0 * 1.30, sym=True)
    add("capsule", "arm_l", 0.030 * hs, a=sh.tolist(), b=elbow.tolist(), ra=r0 * 1.12, rb=r0 * 0.84, sym=True)
    add("sphere", "arm_l", 0.020 * hs, c=elbow.tolist(), r=r0 * 0.86, sym=True)
    add("capsule", "forearm_l", 0.030 * hs, a=elbow.tolist(), b=wrist.tolist(), ra=r0 * 0.86, rb=r0 * 0.58, sym=True)
    # ---------------- hands: palm + thumb + (4 fingers | mitten) ----------------
    hl = 0.190 * sv * st["arm"] ** 0.5 * (1.2 if style == "chibi" else 1) * (sw / sv if style == "chibi" else 1)
    plen, pw, pt = hl * 0.52, hl * 0.46 * L ** 0.25, hl * 0.17 * L ** 0.25
    side = np.array([0.0, 0.0, 1.0])
    add("ell", "hand_l", 0.012 * hs, c=(wrist + dA * plen * 0.50).tolist(), r=P(plen * 0.56, pt, pw * 0.5), ax=[dA.tolist(), up.tolist(), side.tolist()], sym=True)
    base = wrist + dA * plen * 0.92
    finger_pts = {}
    fr = pw * 0.105
    if fingers:
        lens = [1.0, 1.05, 0.97, 0.78]
        for i, name in enumerate(FINGERS[1:]):
            p0 = base + side * (pw * (0.5 - (i + 0.5) / 4) * 0.92) * -1.0 + side * pw * 0.0
            p0 = base + side * pw * (0.36 - 0.24 * i)
            d, pts = dA.copy(), [p0]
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
        add("capsule", "thumb_l", 0.012 * hs, a=t0.tolist(), b=(t0 + td * hl * 0.34).tolist(), ra=pw * 0.17, rb=pw * 0.12, sym=True)
        finger_pts["thumb"] = [t0, t0 + td * hl * 0.17, t0 + td * hl * 0.34]
    # ---------------- legs / feet ----------------
    lx = 1.45 if style == "chibi" else 1.0           # chibi legs are spread so the chunky thighs do not fuse
    hp = np.array([X(0.100) * lx, hipy, 0.0])
    kn = np.array([X(0.096) * lx, Y(0.49 * st["hipmul"]) if style != "chibi" else Y(0.49), 0.012])
    ank_y = max(Y(0.085), 0.075)
    an = np.array([X(0.090) * lx, ank_y, -0.006])
    rt = 0.0850 * sw * L ** 0.6 * bw ** 0.5 * (0.95 if fem else 1)
    add("capsule", "thigh_l", 0.040 * hs, a=hp.tolist(), b=kn.tolist(), ra=rt, rb=rt * 0.64, sym=True)
    add("sphere", "thigh_l", 0.020 * hs, c=kn.tolist(), r=rt * 0.64, sym=True)
    cc = kn + (an - kn) * 0.30 + np.array([0, 0, -0.018])
    add("ell", "shin_l", 0.035 * hs, c=cc.tolist(), r=P(rt * 0.60, (kn[1] - an[1]) * 0.26, rt * 0.60), sym=True)
    add("capsule", "shin_l", 0.025 * hs, a=kn.tolist(), b=an.tolist(), ra=rt * 0.60, rb=rt * 0.40, sym=True)
    fs = sw * st["foot"]
    heel = np.array([an[0], 0.042, an[2] - 0.035 * fs])
    toe = np.array([an[0] * 1.08, 0.030, an[2] + 0.19 * fs])
    add("sphere", "foot_l", 0.020 * hs, c=an.tolist(), r=rt * 0.42, sym=True)
    add("capsule", "foot_l", 0.030 * hs, a=heel.tolist(), b=toe.tolist(), ra=0.040 * fs * L ** 0.3, rb=0.028 * fs * L ** 0.3, sym=True)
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
