"""Commands: SDF blobs, character generator, rigging/skinning/posing, UV, QA checks, views, export, textures."""
import dataclasses
import difflib
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import blob as blobmod
from . import humanoid as character
from . import render, shading, tools, uvtools
from . import skinning as rig
from .args import fail
from .ctx import hex_rgb, parse_color
from .errors import SculptError
from .export import export as core_export
from .materials import Material
from .mesh import Mesh
from .operations import lathe, rotation_matrix
from .profiles import Budget
from .session import command
from .simplify import simplify as core_simplify
from .validation import audit


# ---------------------------------------------------------------- blobs
@command("blob")
def cmd_blob(ctx, a):
    sub = a.pos.pop(0) if a.pos else None
    B = ctx.scene.blobs
    if sub == "list":
        for k, b in B.items():
            ctx.say(f"{k}: {len(b['nodes'])} nodes" + "".join(f"\n  {i}. {n['op']} {n['t']} tag={n.get('tag')} k={n['k']}" for i, n in enumerate(b["nodes"])))
        return
    if sub not in ("new", "add", "mesh", "del", "clear"):
        fail("blob new NAME | blob add NAME sphere|ell|capsule|box ... | blob mesh NAME [cell= tris= refine=0|1|2] | blob list | blob del NAME | blob clear NAME")
    name = a.pos.pop(0) if a.pos else fail("blob needs a NAME")
    if sub == "new":
        B[name] = {"nodes": [], "cell": 0.015}
        ctx.say(f"blob {name} created")
    elif name not in B:
        fail(f"no blob '{name}' (blobs: {' '.join(B) or 'none'})")
    elif sub == "del":
        del B[name]
    elif sub == "clear":
        B[name]["nodes"] = []
    elif sub == "add":
        t = a.pos.pop(0) if a.pos else fail("blob add NAME sphere|ell|capsule|box ...")
        n = {"t": t, "op": a.enum("op", ("add", "sub"), "add"), "k": a.num("k", 0.0), "tag": a.str("tag", "body")}
        if a.str("sym"):
            n["sym"] = a.enum("sym", ("x",), "x")
        if t == "sphere":
            n.update(c=a.vec("c", 3, None, False), r=a.num("r"))
        elif t == "ell":
            n.update(c=a.vec("c", 3, None, False), r=a.vec("r", 3, None))
            rot = a.vec("rot", 3, None, False)
            if rot is not None:
                n["ax"] = rotation_matrix(rot).tolist()
        elif t == "capsule":
            n.update(a=a.vec("a", 3, None, False), b=a.vec("b", 3, None, False), ra=a.num("ra|r"), rb=a.num("rb", a.num("ra|r")))
        elif t == "box":
            n.update(c=a.vec("c", 3, None, False), h=a.vec("h", 3, None), round=a.num("round", 0.0))
            rot = a.vec("rot", 3, None, False)
            if rot is not None:
                n["ax"] = rotation_matrix(rot).tolist()
        else:
            fail("blob node type must be sphere|ell|capsule|box")
        blobmod.validate(n)
        B[name]["nodes"].append(n)
        ctx.say(f"blob {name}: {len(B[name]['nodes'])} nodes")
    elif sub == "mesh":
        cell, tris, out = a.num("cell", B[name].get("cell", 0.015)), a.int("tris"), a.str("name", name)
        mesh, slots, info = blobmod.build(B[name]["nodes"], cell, out)
        lv = a.int("refine", 0)                       # refine=N: N x midpoint split + snap onto the exact SDF (detail beyond the grid limit)
        if lv:
            from . import refine as refinemod
            mesh, slots = refinemod.refine(B[name]["nodes"], mesh, cell, min(lv, 2))
        if tris and len(mesh.faces) > tris:
            mesh = core_simplify(mesh, tris)
        ctx.add(out, mesh, slots, {s: "default" for s in slots}, replace=a.bool("replace", False))
        ctx.say(f"{out}: {len(mesh.faces)} tris, shells={tools.shells(mesh)[0]}, regions={' '.join(slots)}")


# ---------------------------------------------------------------- character generator
def _eye_res(ctx, style):
    """Eyeball tessellation: fine discs for CGi anime/chibi, the legacy 12x12 everywhere else (realtime budgets are tight)."""
    return (72, 96) if ctx.scene.mode == "cgi" and style in ("anime", "toon", "semi") else (36, 48) if ctx.scene.mode == "cgi" and style != "real" else (12, 12)


def _eyes(ctx, name, eyes, style, skinned):
    """Two eyeballs (separate mesh). Slots: white, iris, pupil, iris_rim (limbal ring), eye_hi (two painted highlights). Anime eyes get a
    wider iris and finer tessellation so the iris is a clean disc, not an octagon."""
    cx, cy, cz, r = eyes["center"][0], eyes["center"][1], eyes["center"][2], eyes["radius"]
    rings, seg = _eye_res(ctx, style)
    prof = [[r * np.cos(np.pi * k / rings), max(r * np.sin(np.pi * k / rings), r * 1e-3)] for k in range(rings + 1)]
    prof = sorted(prof, key=lambda p: p[0])
    base = lathe(prof, seg, "eyes", True)
    F = base.faces
    ctr = base.positions[F].astype(np.float64).mean(axis=1)
    Pm = base.positions.astype(np.float64) @ rotation_matrix([-90, 0, 0]).T         # pole -> -Z (looks forward)
    if style != "real":
        Pm = Pm * [1.0, 1.0, (0.60 if style == "real" else 0.45)]          # shallow domes, not bulging spheres (no bug-eye)
    cF = ctr @ rotation_matrix([-90, 0, 0]).T
    cF /= np.maximum(np.linalg.norm(cF, axis=1, keepdims=True), 1e-9)
    ang = np.degrees(np.arccos(np.clip(-cF[:, 2], -1, 1)))                           # angle from the gaze axis
    step = 180.0 / rings
    iris_a = {"real": 31.0, "semi": 48.0, "anime": 80.0, "toon": 56.0, "chibi": 62.0}.get(style, 40.0)
    pupil_a = {"real": 12.0, "semi": 19.0, "anime": 26.0, "toon": 21.0, "chibi": 22.0}.get(style, 15.0)
    iris_a, pupil_a = round(iris_a / step) * step + 1e-6, round(pupil_a / step) * step + 1e-6       # zone borders on ring borders: clean discs
    hi1, hi2 = np.array([0.34, 0.40, -1.0]), np.array([-0.30, -0.34, -1.0])
    hi1, hi2 = hi1 / np.linalg.norm(hi1), hi2 / np.linalg.norm(hi2)
    parts = []
    for sg in (1, -1):
        d = cF * [sg, 1, 1]
        slot = np.where(ang < pupil_a, 2, np.where(ang < iris_a - 5.0, 1, np.where(ang < iris_a, 3, 0)))
        if style != "real":
            hk = 1.15 if style == "anime" else 1.0
            slot = np.where((d @ hi1 > np.cos(np.radians(9.0 * hk))) | (d @ hi2 > np.cos(np.radians(4.5 * hk))), 4, slot)
        parts.append(Mesh(Pm * [sg, 1, 1] + [sg * cx, cy, cz], F if sg > 0 else F[:, ::-1], material_ids=slot, name=name))
    mesh = parts[0].merged(parts[1])
    iris = "#2fa3c7" if style == "anime" else "#3b8fd0" if style == "toon" else "#3b6e8f"
    rim = "#" + "".join(f"{int(int(iris[i:i + 2], 16) * 0.30):02x}" for i in (1, 3, 5))
    for s, c in (("eye_white", "#f4f1ec"), ("iris", iris), ("pupil", "#0b0b0d"), ("iris_rim", rim), ("eye_hi", "#ffffff")):
        if s not in ctx.scene.mats or s in ("eye_white", "pupil"):
            ctx.material(s, color=c, roughness=0.15)
    o = ctx.add(name, mesh, ["eye_white", "iris", "pupil", "iris_rim", "eye_hi"], {s: s for s in ("eye_white", "iris", "pupil", "iris_rim", "eye_hi")}, activate=False, replace=True)
    return o, len(parts[0].positions)


def _decimate_character(mesh, slots, target, detail):
    """QEM decimation that spends `detail` of the budget on head + hands so faces and fingers survive low-poly budgets."""
    from .simplify import simplify_region
    keep = [i for i, n in enumerate(slots) if n == "head" or n.startswith(("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_"))]
    mask = np.isin(mesh.material_ids, keep) if mesh.material_ids is not None else np.zeros(len(mesh.faces), bool)
    if detail <= 0 or not mask.any():
        return core_simplify(mesh, target)
    try:
        return simplify_region(mesh, target, mask, None, share=detail)
    except SculptError:                              # welded protected simplification failed: fall back to uniform QEM (never ship a broken mesh)
        return core_simplify(mesh, target)


@command("gen")
def cmd_gen(ctx, a):
    kind = a.pos.pop(0) if a.pos else None
    if kind != "human":
        fail("gen human [name=hero style=real|semi|anime|toon|chibi sex=n|f|m build=0.5 height= fingers=0|1 pose=apose|tpose armangle=deg ears=round|pointed beard=0..1 cell= tris= facedetail=0.3 polish=3 skin=1 eyes=1 skincolor=#hex replace=1]")
    s = ctx.scene
    style = a.enum("style", tuple(character.STYLES), "real")
    cgi = s.mode == "cgi"
    height = a.num("height", {"real": 1.75, "semi": 1.76, "anime": 1.65, "toon": 1.62, "chibi": 1.0}[style])
    name, sex, build = a.str("name", "hero"), a.enum("sex", ("n", "f", "m"), "n"), a.num("build", 0.5)
    fingers, pose = a.bool("fingers", cgi), a.enum("pose", ("apose", "tpose"), "apose")
    cell_arg = a.has("cell")
    cell = a.num("cell", height / (285 if fingers else 300 if cgi else 210))
    tris = a.int("tris", s.budget["triangles"] if not cgi else 0)
    do_skin, do_eyes, replace = a.bool("skin", True), a.bool("eyes", True), a.bool("replace", False)
    skin_col = parse_color(a.str("skincolor", "#e0ac8c"))
    ctx.uniq(name, replace)
    ch = character.face_minus_z(character.human(height, style, sex, build, fingers, pose, a.num("armangle"), a.enum("ears", ("round", "pointed"), "round"), a.num("beard", 0.0)))
    if not cell_arg:                                 # default resolution adapts to the character's size instead of tripping the grid limit
        cell = blobmod.fit_cell(ch["nodes"], cell)
    mesh, slots, _ = blobmod.build(ch["nodes"], cell, name)
    raw = len(mesh.faces)
    polish = a.int("polish", 3)                      # shrink-free Taubin passes remove marching-cubes voxel stair-stepping before decimation
    if polish > 0:
        mesh = tools.smooth(mesh, iters=polish)
    eyes_tris = 4 * _eye_res(ctx, style)[0] * _eye_res(ctx, style)[1] if do_eyes else 0
    detail = a.num("facedetail", 0.30)              # share of the triangle budget kept for the head and hands (the readable parts)
    if tris and len(mesh.faces) > tris - eyes_tris:
        target = max(500, int((tris - eyes_tris) * 0.97))
        mesh = _decimate_character(mesh, slots, target, detail)
    ctx.material("skin", color=skin_col, roughness=0.65)
    o = ctx.add(name, mesh, slots, {sl: "skin" for sl in slots}, replace=replace)
    lm = ch["landmarks"]
    s.blobs[name] = {"nodes": ch["nodes"], "cell": cell, "face": {"ex": abs(ch["eyes"]["center"][0]), "ey": ch["eyes"]["center"][1], "er": ch["eyes"]["radius"], "chin": lm["chin"], "hs": lm["head"] / 0.23, "style": style}}
    s.rig = {"names": ch["names"], "parents": ch["parents"], "positions": ch["positions"], "slot_bone": ch["slot_bone"]}
    s.pose = {}
    skel = s.skeleton()
    if do_skin:
        j, w = rig.auto_skin(o.mesh, skel, ch["slot_bone"], slots, iters=14 if not cgi else 22)
        o.mesh = o.mesh.replace(joints=j, weights=w)
    msg = f"gen human '{name}' {style}/{sex} {height}m: meshed {raw} -> {len(o.mesh.faces)} tris, {len(skel.names)} bones, regions={len(slots)}"
    if do_eyes:
        eo, n1 = _eyes(ctx, f"{name}_eyes", ch["eyes"], style, do_skin)
        if do_skin:
            idx = {n: i for i, n in enumerate(skel.names)}
            n = len(eo.mesh.positions)
            j = np.zeros((n, 4), np.uint16)
            w = np.zeros((n, 4), np.float32)
            j[:n1, 0], j[n1:, 0] = idx["eye.L"], idx["eye.R"]
            w[:, 0] = 1
            eo.mesh = eo.mesh.replace(joints=j, weights=w)
        msg += f"; eyes: {len(eo.mesh.faces)} tris (separate mesh, seated in the sockets)"
    ctx.say(msg)


# ---------------------------------------------------------------- rig / skin / pose
@command("rig")
def cmd_rig(ctx, a):
    sub = a.pos.pop(0) if a.pos else "show"
    s = ctx.scene
    if sub == "show":
        if not s.rig:
            ctx.say("(no rig) -- `gen human` creates one, or `rig add NAME at=x,y,z [parent=NAME]`")
            return
        r = s.rig
        for i, n in enumerate(r["names"]):
            ctx.say(f"{i:3d} {n:16s} parent={r['names'][r['parents'][i]] if r['parents'][i] >= 0 else '-':14s} at={','.join(f'{x:.3f}' for x in r['positions'][i])}")
    elif sub == "add":
        name = a.pos.pop(0) if a.pos else fail("rig add NAME at=x,y,z [parent=NAME]")
        at, parent = a.vec("at", 3, None, False), a.str("parent")
        if not at:
            fail("rig add needs at=x,y,z")
        if s.rig is None:
            s.rig = {"names": [], "parents": [], "positions": [], "slot_bone": {}}
        r = s.rig
        if name in r["names"]:
            fail(f"bone '{name}' exists")
        if parent is None and r["names"]:
            fail("rig add needs parent= (the skeleton has exactly one root)")
        if parent is not None and parent not in r["names"]:
            fail(f"no parent bone '{parent}'")
        r["names"].append(name)
        r["parents"].append(r["names"].index(parent) if parent else -1)
        r["positions"].append(at)
        ctx.say(f"bone {name} added ({len(r['names'])} total)")
    elif sub == "map":
        if len(a.pos) < 2 or not s.rig:
            fail("rig map SLOT BONE  (initial skin region -> bone)")
        s.rig["slot_bone"][a.pos[0]] = a.pos[1]
        a.pos.clear()
    elif sub == "clear":
        s.rig, s.pose = None, {}
    else:
        fail("rig show|add|map|clear")


@command("skin")
def cmd_skin(ctx, a):
    sub = a.pos.pop(0) if a.pos else "auto"
    s = ctx.scene
    if not s.rig:
        fail("no rig: `gen human` or `rig add ...` first")
    skel = s.skeleton()
    targets = [ctx.obj(a)] if (a.pos or a.has("obj|o") or s.active) else []
    for o in targets:
        if sub == "clear":
            o.mesh = o.mesh.replace(joints=None, weights=None)
        elif sub == "auto":
            slot_bone = s.rig.get("slot_bone") or {}
            j, w = rig.auto_skin(o.mesh, skel, slot_bone, o.slots, iters=a.int("iters", 14), alpha=a.num("alpha", 0.65), limit=min(4, a.int("limit", 4)))
            o.mesh = o.mesh.replace(joints=j, weights=w)
            ctx.say(f"skinned {o.name}: {len(o.mesh.positions)} verts, max {int((w > 0).sum(axis=1).max())} influences")
        else:
            fail("skin auto|clear [obj] [iters= alpha= limit=]")


@command("pose")
def cmd_pose(ctx, a):
    s = ctx.scene
    if not s.rig:
        fail("no rig")
    names = s.rig["names"]
    preset = a.str("preset")
    if a.pos and a.pos[0] == "reset":
        s.pose = {}
        ctx.say("pose reset")
        return
    if preset:
        if preset not in rig.POSES:
            fail(f"preset must be one of {' '.join(rig.POSES)}")
        s.pose = {k: v for k, v in rig.POSES[preset].items()}
    if a.pos:
        if a.pos[0] not in names:
            fail(f"no bone '{a.pos[0]}'. Bones: {' '.join(names[:12])} ...")
        rot = a.vec("rot", 3, None, False)
        loc = a.vec("loc", 3, None, False)
        if rot is None and loc is None:
            fail("pose BONE rot=rx,ry,rz [loc=x,y,z]  (degrees about the rest-pose world axes through the joint)")
        s.pose[a.pos[0]] = {"rot": rot or [0, 0, 0], "loc": loc or [0, 0, 0]}
    ctx.say(f"pose: {len(s.pose)} bones posed (view pose=1 to see it; the exported rest pose is unchanged)")


# ---------------------------------------------------------------- UV
@command("uv")
def cmd_uv(ctx, a):
    sub = a.pos.pop(0) if a.pos else "smart"
    o = ctx.obj(a)
    if sub == "smart":
        m, info = uvtools.smart_unwrap(o.mesh, a.num("angle", 66.0), a.num("margin", 0.006))
        o.mesh = m.replace(name=o.name)
        rep = uvtools.uv_report(o.mesh)
        ctx.say(f"uv {o.name}: {info['charts']} charts, coverage {rep['coverage']*100:.0f}%, overlap {rep['overlap_share']*100:.2f}%, stretch(p95 log-ratio) {info['stretch_p95']:.2f}")
    elif sub == "info":
        ctx.say(str(uvtools.uv_report(o.mesh)))
    elif sub == "clear":
        o.mesh = o.mesh.replace(uv=None)
    elif sub == "layout":
        out = Path(a.str("out", f"out/{o.name}_uv.png"))
        out.parent.mkdir(parents=True, exist_ok=True)
        render.uv_layout(o.mesh, a.int("size", 1024)).save(out)
        ctx.say(f"wrote {out}")
    else:
        fail("uv smart|info|layout|clear [obj] [angle= margin= out= size=]")


# ---------------------------------------------------------------- QA
def _symmetry(m, axis=0, tol=0.012):
    """Share of vertices whose mirror image lies on the surface (within tol * height). Robust to decimation."""
    P = m.positions.astype(np.float64)
    tri = P[m.faces]
    rng = np.random.default_rng(1)
    area = m.areas.astype(np.float64)
    pick = rng.choice(len(tri), size=min(60000, 12 * len(tri)), p=area / area.sum())
    w = rng.dirichlet((1, 1, 1), size=len(pick))
    surf = np.einsum("nk,nkc->nc", w, tri[pick])
    Q = P.copy()
    Q[:, axis] *= -1
    d, _ = cKDTree(np.concatenate((surf, P))).query(Q)
    h = float(np.ptp(P[:, 1])) or 1.0
    return float((d < tol * h).mean())


@command("check", undo=False)
def cmd_check(ctx, a):
    s = ctx.scene
    objs = [ctx.obj(a)] if (a.pos or a.has("obj|o")) else [o for o in s.objs.values() if o.visible]
    strict, allow_open = a.bool("strict", False), a.bool("open", False)
    budget, skel = Budget(**s.budget), s.skeleton()
    total_tris = total_exp = 0
    fails = 0
    for o in objs:
        m = o.mesh
        r = audit(m, budget, skel if m.weights is not None else None, allow_open=allow_open)
        textured = any(s.mats.get(o.material_of(sl), {}).get("texture") for sl in o.slots)
        extra, warn = [], [w["message"] for w in r["warnings"] if w["code"] != "NO_UV" or textured]    # UVs only matter for textured materials
        err = [e["message"] for e in r["errors"]]
        cnt, _ = tools.shells(m)
        if cnt > 1:
            warn.append(f"{cnt} separate shells (floating/detached parts? intended only for eyes/accessories)")
        sym = _symmetry(m)
        extra.append(f"symmetry-x {sym * 100:.0f}%")
        if m.uv is not None:
            u = uvtools.uv_report(m)
            extra.append(f"uv coverage {u['coverage'] * 100:.0f}%")
            if u["overlap_share"] > 0.01:
                warn.append(f"UV overlap: {u['overlap_share'] * 100:.1f}% of used texels are covered twice")
            if u["outside"]:
                err.append("UV outside 0..1")
        if m.weights is not None:
            extra.append(f"skinned ({int((m.weights > 0).sum(axis=1).max())} max influences)")
        P = m.positions[m.faces].astype(np.float64)
        e = np.stack([np.linalg.norm(P[:, i] - P[:, (i + 1) % 3], axis=1) for i in range(3)], 1)
        sliver = float((e.max(1) > 6 * np.sqrt(np.maximum(m.areas * 4 / np.sqrt(3), 1e-18))).mean()) if len(P) else 0
        if sliver > 0.05:
            warn.append(f"{sliver * 100:.0f}% sliver triangles (poor shading/deformation; smooth or remesh)")
        total_tris += len(m.faces)
        total_exp += r["metrics"].get("export_vertices", 0)
        tag = "FAIL" if err else "WARN" if warn else "PASS"
        fails += bool(err)
        ctx.say(f"[{tag}] {o.name}: {len(m.faces)} tris, {r['metrics'].get('export_vertices', 0)} export verts, " + ", ".join(extra))
        for x in err:
            ctx.say(f"   error: {x}")
        for x in warn:
            ctx.say(f"   warn: {x}")
    if s.mode == "realtime" or total_tris > budget.triangles:
        over = total_tris > budget.triangles
        ctx.say(f"[{'FAIL' if over else 'PASS'}] scene budget ({s.mode}): {total_tris}/{budget.triangles} tris, {total_exp}/{budget.vertices} export verts")
        fails += over
    ctx.say("review by eye (cannot be measured): silhouette/proportions from `view sheet`, deformation from `view poses`, texture seams, reference match.")
    if strict and fails:
        fail(f"{fails} check(s) failed")


# ---------------------------------------------------------------- views
def _items(ctx, objs, mode, pose, bone):
    s, items = ctx.scene, []
    skel = s.skeleton() if pose and s.rig else None
    for o in objs:
        m = o.mesh
        mats = [s.mats.get(o.material_of(sl), s.mats["default"]) for sl in o.slots]
        cols = np.array([hex_rgb(mt["color"]) for mt in mats])
        fs = np.clip(ctx.face_slots(o), 0, len(cols) - 1)
        col = cols[fs] if mode in ("mat", "toon", "pbr") else None
        pos = rig.skin_positions(m, skel, s.pose) if skel is not None and m.weights is not None else None
        extra = {}
        if mode == "toon":
            # toon attributes live on the material: grad= (bottom colour), shine= (hair band), gloss= (hard specular)
            c2 = np.array([hex_rgb(mt["grad"]) if mt.get("grad") else hex_rgb(mt["color"]) for mt in mats])
            gl = np.array([float(mt["gloss"]) if mt.get("gloss") is not None else max(0.0, 0.9 - 1.2 * float(mt.get("roughness", 0.8))) for mt in mats])
            sh = np.array([float(mt.get("shine") or 0.0) for mt in mats])
            P_ = np.asarray(pos if pos is not None else m.positions, np.float64)
            fy = P_[m.faces][..., 1].mean(axis=1)
            names = [o.material_of(sl) for sl in o.slots]                   # lines and gradients follow MATERIALS, not skin regions
            mid = np.array([sorted(set(names)).index(n) for n in names])[fs]
            yr = np.tile([[0.0, 1.0]], (len(m.faces), 1))
            for k in np.unique(mid):
                sel = mid == k
                yr[sel] = (fy[sel].min() - 1e-4, fy[sel].max() + 1e-4)
            sf = np.array([float(mt.get("soft") or 0.0) for mt in mats])
            gm = np.array([0.0 if (mt.get("gradmode") or "linear") == "linear" else 1.0 for mt in mats])
            gc = np.zeros((len(m.faces), 3), np.float32)
            gr = np.ones(len(m.faces), np.float32)
            triP = P_[m.faces]
            cent = triP.mean(axis=1)
            for k in np.unique(fs):                          # radial gradient: centre = region centroid, radius = farthest vertex
                if gm[k]:
                    sel = fs == k
                    c = cent[sel].mean(axis=0)
                    gc[sel] = c
                    gr[sel] = max(float(np.linalg.norm(triP[sel].reshape(-1, 3) - c, axis=1).max()), 1e-4)
            extra = dict(color2=c2[fs], yr=yr, gloss=gl[fs], shine=sh[fs], gid=mid, soft=sf[fs], gmode=gm[fs], gc=gc, gr=gr)
        if mode == "pbr":
            extra = dict(rough=np.array([float(mt.get("roughness", 0.6)) for mt in mats])[fs],
                         metal=np.array([float(mt.get("metallic", 0.0)) for mt in mats])[fs])
        scalar = None
        if mode == "weights":
            if m.weights is None or not s.rig:
                fail(f"'{o.name}' is not skinned")
            names = s.rig["names"]
            if bone not in names:
                fail(f"view mode=weights needs bone=NAME (bones: {' '.join(names[:10])} ...)")
            scalar = (m.weights * (m.joints == names.index(bone))).sum(axis=1)
        items.append(dict(mesh=m, positions=pos, color=col, scalar=scalar, **extra))
    return items


FOCUS_ALIASES = {      # alias -> (bone, offset in metres at 1.75 m height, radius at 1.75 m height)
    "head": ("head", (0.0, 0.10, 0.0), 0.15), "face": ("head", (0.0, 0.10, 0.0), 0.12),
    "hand": ("hand.L", (-0.07, -0.07, 0.0), 0.14), "hands": ("hand.L", (-0.07, -0.07, 0.0), 0.14),
    "foot": ("foot.L", (0.0, 0.03, -0.05), 0.20), "torso": ("chest", (0.0, -0.10, 0.0), 0.45),
    "arm": ("forearm.L", (0.0, 0.0, 0.0), 0.35), "leg": ("shin.L", (0.0, 0.0, 0.0), 0.55),
}


def _focus_bounds(ctx, items, spec, radius):
    """Framing box for `view ... focus=`: x,y,z | a rig bone name | head|face|hand|foot|torso|arm|leg; `fr=` radius in metres.

    Lets an agent inspect faces, hands and feet at full render resolution instead of squinting at a whole-body view."""
    rig_ = ctx.scene.rig
    top = max(float(it["mesh"].positions[:, 1].max()) for it in items)
    k = max(top, 0.3) / 1.75                      # alias offsets/radii scale with the character (chibi, props)
    if re.fullmatch(r"[-+0-9.eE]+(,[-+0-9.eE]+){2}", spec.replace(" ", "")):
        c, r = np.array([float(x) for x in spec.split(",")]), radius or 0.2
    else:
        bone, off, r0 = FOCUS_ALIASES.get(spec.lower(), (spec, (0.0, 0.0, 0.0), 0.2))
        if not rig_ or bone not in rig_["names"]:
            near = difflib.get_close_matches(spec, list(FOCUS_ALIASES) + (rig_["names"] if rig_ else []), 3)
            fail(f"view focus='{spec}': use x,y,z | head|face|hand|foot|torso|arm|leg | a bone name" + (f" (did you mean {', '.join(near)}?)" if near else ""))
        c = np.array(rig_["positions"][rig_["names"].index(bone)], float) + np.array(off) * k
        r = radius or r0 * k
    return c - r, c + r


@command("view", undo=False)
def cmd_view(ctx, a):
    s = ctx.scene
    which = a.pos[0] if a.pos else a.str("v|view", "sheet")
    objs = [s.objs[n] for n in a.list("obj|o", [])] if a.has("obj|o") else [o for o in s.objs.values() if o.visible]
    if not objs:
        fail("nothing to view")
    mode, size, pose, bone = a.enum("mode", render.MODES, "clay"), a.int("size", 560), a.bool("pose", False), a.str("bone")
    persp = a.num("persp", 0.0)
    ext = a.str("fmt", "png")
    out = Path(a.str("out", f"out/{which}.{ext}"))
    toon_kw = dict(lw=a.num("ink", 1.0), ss=a.int("ss", 3 if mode == "toon" else 2), label=a.bool("label", mode not in ("toon", "pbr")), show_scale=a.bool("scale", mode not in ("toon", "pbr")), floor=a.bool("floor", False),
                   lightaz=a.num("lightaz", None), lightel=a.num("lightel", None), exposure=a.num("exposure", 1.0), crease=a.num("crease", shading.DEFAULT_CREASE))
    if a.has("bg"):
        toon_kw["bg"] = hex_rgb(parse_color(a.str("bg")))
    items = _items(ctx, objs, mode, pose or which == "poses", bone)
    focus = _focus_bounds(ctx, items, a.str("focus"), a.num("fr", 0.0)) if a.has("focus") else None
    if which == "poses":
        s.skeleton()
        if not s.rig:
            fail("no rig to pose")
        base = _items(ctx, objs, mode, False, bone)
        lo = np.min([it["mesh"].positions.min(0) for it in base], axis=0) - 0.4
        hi = np.max([it["mesh"].positions.max(0) for it in base], axis=0) + 0.4
        ims, saved = [], s.pose
        for name in a.list("set", ["arms_up", "reach", "elbows", "squat", "stride", "twist", "bow"]):
            if name not in rig.POSES:
                fail(f"unknown pose '{name}'. Presets: {' '.join(rig.POSES)}")
            s.pose = rig.POSES[name]
            its = _items(ctx, objs, mode, True, bone)
            im = render.render(its, "front" if name != "twist" else "3q", size // 2 + 100, mode, persp=persp, bounds=(lo, hi), **{**toon_kw, "label": False, "show_scale": False})
            from PIL import ImageDraw
            ImageDraw.Draw(im).text((8, 6), name, fill=(30, 30, 40))
            ims.append(im)
        s.pose = saved
        img = render.sheet(ims)
    elif which in ("sheet", "turn"):
        default = list(render.SHEET) if which == "sheet" else [f"az{x}" for x in range(0, 360, 45)]
        names = a.list("views", default)
        pb = np.concatenate([(it["positions"] if it["positions"] is not None else it["mesh"].positions) for it in items])
        bnds = focus or (pb.min(0), pb.max(0))

        def _ang(v):
            try:
                return render.parse_view(v)
            except ValueError:
                fail(f"view '{v}': use {'|'.join(render.VIEWS)} or azDEG[elDEG] (e.g. az200el25)")
        ims = [render.render(items, _ang(v), size, mode, persp=persp, bounds=bnds, **toon_kw) for v in names]
        if a.has("inset"):                              # append a close-up panel (face/hand/...) to the sheet
            fb = _focus_bounds(ctx, items, a.str("inset"), a.num("fr", 0.0))
            iv = a.str("iview", "front" if a.str("inset") in ("face", "head") else "3q")
            try:
                iang = render.parse_view(iv)
            except ValueError:
                fail(f"view iview={iv}: use {'|'.join(render.VIEWS)} or azDEG[elDEG]")
            ims.append(render.render(items, iang, size, mode, persp=persp, bounds=fb, **toon_kw))
            from PIL import ImageDraw
            ImageDraw.Draw(ims[-1]).text((8, 6), a.str("ilabel", a.str("inset")), fill=(30, 30, 40))
        img = render.sheet(ims)
    else:
        try:
            ang = render.parse_view(which)
        except ValueError:
            fail(f"view: front|back|left|right|top|bottom|3q|sheet|turn|poses|azDEG[elDEG]  (got '{which}')")
        img = render.render(items, ang, size, mode, persp=persp, bounds=focus, **toon_kw)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in (".jpg", ".jpeg"):
        img.convert("RGB").save(out, quality=a.int("quality", 95), subsampling=0, optimize=True)
    else:
        img.save(out)
    ctx.say(f"wrote {out} ({img.width}x{img.height}) mode={mode}{' pose' if pose else ''}")


# ---------------------------------------------------------------- export / textures
@command("export", undo=False)
def cmd_export(ctx, a):
    s = ctx.scene
    if not a.pos:
        fail("export FILE.glb|.obj [obj ...] [force=1]")
    path = Path(a.pos.pop(0))
    objs = [s.objs[n] for n in a.pos if n in s.objs] if a.pos else [o for o in s.objs.values() if o.visible]
    for n in a.pos:
        if n not in s.objs:
            fail(f"no object '{n}'")
    a.pos.clear()
    force = a.bool("force", False)
    if not objs:
        fail("nothing to export")
    budget, skel = Budget(**s.budget), s.skeleton()
    names, mats, parts = [], [], []
    for o in objs:
        r = audit(o.mesh, budget, skel if o.mesh.weights is not None else None)
        errs = [e["message"] for e in r["errors"]]
        if errs and not force:
            fail(f"'{o.name}' failed checks ({'; '.join(errs)}). Fix it, or force=1 to export anyway.")
        remap = []
        for sl in o.slots:
            mn = o.material_of(sl)
            if mn not in names:
                names.append(mn)
                d = dict(s.mats.get(mn, s.mats["default"]))
                d["name"] = mn
                known = {f.name for f in dataclasses.fields(Material)}      # toon-only keys (grad/shine/gloss) are renderer data, not glTF
                mats.append(Material(**{k: v for k, v in d.items() if k in known}))
            remap.append(names.index(mn))
        parts.append(o.mesh.replace(material_ids=np.asarray(remap)[ctx.face_slots(o)], name=o.name))
    use_skel = skel if any(p.weights is not None for p in parts) and path.suffix.lower() == ".glb" else None
    try:
        files = core_export(parts, mats, path, use_skel, s.mode, Path.cwd(), s.budget["texture_size"])
    except SculptError:
        raise
    tris = sum(len(p.faces) for p in parts)
    ctx.say(f"exported {', '.join(str(f) for f in files)}: {len(parts)} mesh(es), {tris} tris, {len(mats)} material(s)" + (f", {len(skel.names)} bones" if use_skel else ""))


@command("tex")
def cmd_tex(ctx, a):
    sub = a.pos.pop(0) if a.pos else None
    s = ctx.scene
    if sub == "assign":
        if len(a.pos) < 2:
            fail("tex assign MATERIAL FILE.png")
        mat, f = a.pos[0], a.pos[1]
        a.pos.clear()
        if not Path(f).exists():
            fail(f"texture file not found: {f}")
        ctx.material(mat, texture=f)
        ctx.say(f"material {mat} base colour texture = {f}")
    elif sub == "uvguide":
        o = ctx.obj(a)
        if o.mesh.uv is None:
            fail(f"'{o.name}' has no UVs: run `uv smart {o.name}` first")
        out = Path(a.str("out", f"out/{o.name}_uvguide.png"))
        out.parent.mkdir(parents=True, exist_ok=True)
        render.uv_layout(o.mesh, a.int("size", s.budget["texture_size"])).save(out)
        ctx.say(f"wrote {out}: open it in APainty (`apainty open {out}`), paint on layers, export a PNG, then `tex assign MATERIAL FILE.png`")
    elif sub == "apainty":
        exe = shutil.which("apainty")
        if not exe:
            fail("the `apainty` CLI is not installed", "get it from https://github.com/Miomio989/APainty (Node.js >= 18) and put bin/apainty.js on PATH as `apainty`")
        script = a.str("script")
        project = a.str("project", ".apainty")
        if not script:
            fail('tex apainty script="open out/hero_uvguide.png ; ..." [project=DIR]')
        r = subprocess.run([exe, "-p", project, "-c", script], capture_output=True, text=True, timeout=300)
        ctx.say((r.stdout + r.stderr).strip() or "apainty ok")
        if r.returncode:
            fail("apainty reported an error (see output above)")
    else:
        fail("tex assign MATERIAL FILE | tex uvguide [obj] [out= size=] | tex apainty script=\"...\"")
