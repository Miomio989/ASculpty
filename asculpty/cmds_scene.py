"""Commands: project/scene management, materials, selection, primitives, mesh editing."""
import re
from pathlib import Path

import numpy as np

from . import prims, tools
from .args import fail
from .ctx import parse_color
from .expr import compile_expr
from .operations import lathe, rotation_matrix
from .project import TIERS, budget_for
from .session import command
from .simplify import simplify as core_simplify

AX = {"x": 0, "y": 1, "z": 2}


def stats(o):
    m = o.mesh
    n, _ = tools.shells(m) if len(m.faces) else (0, None)
    lo, hi = m.bounds() if len(m.positions) else (np.zeros(3), np.zeros(3))
    return len(m.positions), len(m.faces), n, "x".join(f"{x:.3f}".rstrip("0").rstrip(".") for x in hi - lo)


@command("help", undo=False)
def cmd_help(ctx, a):
    f = Path(__file__).resolve().parent.parent / "docs" / "SESSION.md"
    txt = f.read_text() if f.exists() else "manual missing (docs/SESSION.md)"
    if a.pos:
        parts = re.split(r"\n(?=## )", txt)
        hit = [p for p in parts if a.pos[0].lower() in p.split("\n")[0].lower()]
        txt = "\n".join(hit) if hit else f"no topic '{a.pos[0]}'. Topics: " + " | ".join(p.split("\n")[0].lstrip("# ") for p in parts)
    ctx.say(txt)


@command("info", undo=False)
def cmd_info(ctx, a):
    s = ctx.scene
    detail = a.bool("detail", False)
    b = s.budget
    ctx.say(f"project '{s.name}' mode={s.mode} budget={b['triangles']} tris/{b['vertices']} verts, tex<={b['texture_size']}px, bones<={b['bones']} active={s.active or '-'}")
    for o in s.objs.values():
        v, f, sh, size = stats(o)
        m = o.mesh
        ctx.say(f"  {o.name}{'' if o.visible else ' (hidden)'}  verts={v} tris={f} shells={sh} size={size} slots={','.join(o.slots[:8])}{'...' if len(o.slots) > 8 else ''} "
                f"uv={'yes' if m.uv is not None else 'no'} skin={'yes' if m.weights is not None else 'no'}"
                + (" sets=" + ",".join(f"{k}:{v['t']}{len(v['i'])}" for k, v in o.sets.items()) if o.sets else ""))
    if s.rig:
        ctx.say(f"  rig: {len(s.rig['names'])} bones, root={s.rig['names'][0]}, pose={'yes' if s.pose else 'rest'}")
    if s.blobs:
        ctx.say("  blobs: " + " ".join(f"{k}({len(v['nodes'])} nodes)" for k, v in s.blobs.items()))
    if detail:
        for k, m in s.mats.items():
            ctx.say(f"  mat {k} {m['color']} rough={m['roughness']} metal={m['metallic']} tex={m['texture']}")


@command("list", undo=False)
def cmd_list(ctx, a):
    ctx.say(" ".join(ctx.scene.objs) or "(no objects)")


@command("use")
def cmd_use(ctx, a):
    ctx.scene.active = ctx.obj(a).name
    ctx.say(f"active={ctx.scene.active}")


@command("del")
def cmd_del(ctx, a):
    names = list(a.pos) or [ctx.obj(a).name]
    for n in names:
        if n not in ctx.scene.objs:
            fail(f"no object '{n}'")
        del ctx.scene.objs[n]
        if ctx.scene.active == n:
            ctx.scene.active = next(reversed(ctx.scene.objs), None)
    a.pos.clear()
    ctx.say("deleted " + " ".join(names))


@command("rename")
def cmd_rename(ctx, a):
    o = ctx.obj(a)
    to = a.pos[0] if a.pos else a.str("to")
    if not to:
        fail("rename OBJ NEWNAME")
    a.pos.clear()
    ctx.uniq(to)
    del ctx.scene.objs[o.name]
    if ctx.scene.active == o.name:
        ctx.scene.active = to
    o.name, o.mesh = to, o.mesh.replace(name=to)
    ctx.scene.objs[to] = o


@command("dup")
def cmd_dup(ctx, a):
    o = ctx.obj(a)
    name, at, sel = a.str("name", o.name + "_copy"), a.vec("at", 3, None), ctx.sel_name(a)
    m = tools.extract_faces(o.mesh, ctx.fidx(o, sel, "dup")) if sel else o.mesh
    if at:
        m = m.replace(positions=m.positions + np.asarray(at))
    n = ctx.add(name, m, list(o.slots), dict(o.slot_mat), replace=a.bool("replace", False))
    ctx.say(f"dup {o.name} -> {n.name} ({len(m.faces)} tris)")


@command("undo", undo=False, special=True)
def _undo(ctx, a):
    pass


@command("redo", undo=False, special=True)
def _redo(ctx, a):
    pass


@command("history", undo=False, special=True)
def _history(ctx, a):
    pass


@command("mode")
def cmd_mode(ctx, a):
    s = ctx.scene
    mode = a.enum("mode|m", ("realtime", "cgi"), s.mode)
    tier = a.str("tier")
    if tier and tier not in TIERS:
        fail(f"tier must be one of {'|'.join(TIERS)}")
    s.mode, s.budget = mode, budget_for(mode, tier, a.int("tris"), a.int("tex"))
    ctx.say(f"mode={mode} budget={s.budget['triangles']} tris, textures<={s.budget['texture_size']}px")


@command("mat")
def cmd_mat(ctx, a):
    sub = a.pos[0] if a.pos and a.pos[0] in ("list", "assign") else "set"
    if sub == "list":
        for k, m in ctx.scene.mats.items():
            ctx.say(f"{k} {m['color']} rough={m['roughness']} metal={m['metallic']} tex={m['texture']}")
        return
    if sub == "assign":
        if len(a.pos) < 2:
            fail("mat assign MATNAME [obj] [sel=@ smooth=N]")
        name = a.pos[1]
        del a.pos[:2]
        o = ctx.obj(a)
        sel = ctx.sel_name(a)
        faces = ctx.fidx(o, sel, "mat assign") if sel else np.arange(len(o.mesh.faces))
        smooth = a.int("smooth", 0)
        if smooth > 0:                                   # majority-vote the painted region so panel borders have no triangle-scale spurs
            m = np.zeros(len(o.mesh.faces), bool)
            m[faces] = True
            faces = np.flatnonzero(tools.smooth_region(o.mesh, m, smooth))
        ctx.material(name)
        k = ctx.slot(o, name)
        o.slot_mat[name] = name
        ids = ctx.face_slots(o).copy()
        ids[faces] = k
        o.mesh = o.mesh.replace(material_ids=ids)
        ctx.say(f"{len(faces)} faces -> {name}")
        return
    name = a.pos[0] if a.pos else a.str("name")
    if not name:
        fail("mat NAME [color=#hex grad=#hex(bottom colour, toon) gradmode=linear|radial shine=0|1 gloss=0..1 soft=0..1(toon normal smoothing) rough=0..1 metal=0..1] | mat list | mat assign NAME [obj] [sel=@]")
    c, g = a.str("color"), a.str("grad")
    ctx.material(name, color=parse_color(c) if c else None, roughness=a.num("rough"), metallic=a.num("metal"),
                 grad=parse_color(g) if g else None, gradmode=a.enum("gradmode", ("linear", "radial"), None),
                 shine=a.num("shine"), gloss=a.num("gloss"), soft=a.num("soft"))
    for k in ("rough", "metal"):
        v = ctx.scene.mats[name]["roughness" if k == "rough" else "metallic"]
        if not 0 <= v <= 1:
            fail(f"{k} must be in 0..1")
    ctx.say(f"mat {name} {ctx.scene.mats[name]['color']}")


@command("slotmat")
def cmd_slotmat(ctx, a):
    """slotmat SLOT MATERIAL [obj]: point a region/slot at a scene material (e.g. all body regions -> skin)."""
    if len(a.pos) < 2:
        fail("slotmat SLOT|* MATERIAL [obj]")
    slot, mat = a.pos[0], a.pos[1]
    del a.pos[:2]
    o = ctx.obj(a)
    ctx.material(mat)
    for s in (o.slots if slot == "*" else [slot]):
        if s not in o.slots:
            fail(f"object '{o.name}' has no slot '{s}' (has: {' '.join(o.slots)})")
        o.slot_mat[s] = mat
    ctx.say(f"slots {'*' if slot == '*' else slot} -> material {mat}")


# ---------------------------------------------------------------- selection
@command("select", undo=False)
def cmd_select(ctx, a):
    o = ctx.obj(a)
    m = o.mesh
    name, typ = a.str("name", "sel"), a.enum("type", ("v", "f"), "f")
    mode = a.enum("mode", ("new", "add", "sub", "and"), "new")
    P, F = m.positions.astype(np.float64), m.faces
    if typ == "f":
        pts = P[F].mean(axis=1)
        nn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        area = np.linalg.norm(nn, axis=1) / 2
        nrm = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-20)
    else:
        pts, nrm, area = P, m.vertex_normals().astype(np.float64), np.zeros(len(P))
    N = len(pts)
    idx = np.arange(N)
    keep, state = np.ones(N, bool), {"any": a.bool("all", False)}
    sym = a.enum("sym", tuple(AX), None)
    sa = AX[sym] if sym else -1

    def restrict(fn):
        state["any"] = True
        r = fn(pts, nrm)
        if sa >= 0:
            p2, n2 = pts.copy(), nrm.copy()
            p2[:, sa] *= -1
            n2[:, sa] *= -1
            r = r | fn(p2, n2)
        keep[:] &= r

    box = a.vec("box", 6, None, False)
    if box:
        lo, hi = np.minimum(box[:3], box[3:]), np.maximum(box[:3], box[3:])
        restrict(lambda p, n: np.all((p >= lo) & (p <= hi), axis=1))
    sph = a.vec("sphere", 4, None, False)
    if sph:
        restrict(lambda p, n: np.linalg.norm(p - np.array(sph[:3]), axis=1) <= sph[3])
    where = a.str("where")
    if where:
        fn = compile_expr(where, ["x", "y", "z", "nx", "ny", "nz", "area", "idx"])
        restrict(lambda p, n: fn(x=p[:, 0], y=p[:, 1], z=p[:, 2], nx=n[:, 0], ny=n[:, 1], nz=n[:, 2], area=area, idx=idx))
    nd, tol = a.vec("normal", 3, None, False), a.num("tol", 30)
    if nd:
        d = np.asarray(nd) / max(np.linalg.norm(nd), 1e-12)
        restrict(lambda p, n: n @ d >= np.cos(np.radians(tol)))
    slots_sel = a.list("slot|mat", None)
    if slots_sel:
        for s in slots_sel:
            if s not in o.slots:
                fail(f"object '{o.name}' has no slot '{s}' (has: {' '.join(o.slots)})")
        fm = np.isin(ctx.face_slots(o), [o.slots.index(s) for s in slots_sel])
        if typ == "f":
            restrict(lambda p, n: fm)
        else:
            vm = np.zeros(len(P), bool)
            vm[F[fm].ravel()] = True
            restrict(lambda p, n: vm)
    ids = a.list("ids", None)
    if ids:
        s = set()
        for t in ids:
            r = re.fullmatch(r"(\d+)-(\d+)", t)
            if r:
                s.update(range(int(r[1]), int(r[2]) + 1))
            elif t.isdigit():
                s.add(int(t))
            else:
                fail(f"ids: bad token '{t}'")
        restrict(lambda p, n: np.isin(idx, list(s)))
    shell = a.int("shell")
    if shell is not None:
        cnt, lab = tools.shells(m)
        if typ == "f":
            restrict(lambda p, n: lab == shell)
        else:
            vm = np.zeros(len(P), bool)
            vm[F[lab == shell].ravel()] = True
            restrict(lambda p, n: vm)
    frm = a.str("from")
    if frm:
        s = ctx.get_set(o, frm)
        if typ == "v":
            vm = ctx.vmask(o, frm)
            restrict(lambda p, n: vm)
        else:
            fm = np.zeros(N, bool)
            fm[ctx.fidx(o, frm, required=False)] = True
            restrict(lambda p, n: fm)
        del s
    grow, shrink, invert, none = a.int("grow", 0), a.int("shrink", 0), a.bool("invert", False), a.bool("none", False)
    if not state["any"] and not (invert or none or grow or shrink):
        fail("select needs a predicate: all=1 | box= | sphere= | where=\"y>1\" | normal= | slot= | ids= | shell= | from= | none=1 | invert=1")
    cur = np.zeros(N, bool) if none else keep.copy()
    if not state["any"] and not none and name in o.sets and o.sets[name]["t"] == typ:   # grow/shrink/invert modify the existing set
        cur = np.zeros(N, bool)
        cur[o.sets[name]["i"]] = True
    sm = a.int("smooth", 0)
    if sm > 0 and typ == "f":                         # majority-vote the face set: clean region borders (e.g. a garment neckline)
        cur = tools.smooth_region(m, cur, sm)
    A = tools.adjacency(m)
    for _ in range(grow):
        if typ == "v":
            cur = cur | (A @ cur.astype(float) > 0)
        else:
            vm = np.zeros(len(P), bool)
            vm[F[cur].ravel()] = True
            cur = vm[F].any(axis=1)
    for _ in range(shrink):
        if typ == "v":
            cur = cur & ~(A @ (~cur).astype(float) > 0)
        else:
            bad = np.zeros(len(P), bool)
            bad[F[~cur].ravel()] = True
            cur = cur & ~bad[F].any(axis=1)
    if invert:
        cur = ~cur
    if mode != "new" and name in o.sets:
        old = np.zeros(N, bool)
        s = o.sets[name]
        if s["t"] == typ:
            old[s["i"]] = True
        elif typ == "v":
            old = ctx.vmask(o, name)
        else:
            old[ctx.fidx(o, name, required=False)] = True
        cur = old | cur if mode == "add" else old & ~cur if mode == "sub" else old & cur
    ctx.set_sel(o, name, typ, np.flatnonzero(cur))
    c = pts[cur].mean(axis=0) if cur.any() else None
    ctx.say(f"'{name}' {'faces' if typ == 'f' else 'verts'}: {int(cur.sum())}/{N}" + (f" centre={','.join(f'{x:.3f}' for x in c)}" if c is not None else ""))


@command("sets", undo=False)
def cmd_sets(ctx, a):
    o = ctx.obj(a)
    d = a.str("del")
    if d:
        o.sets.pop(d, None)
        ctx.say(f"deleted set {d}")
        return
    ctx.say("\n".join(f"{k}: {'faces' if v['t'] == 'f' else 'verts'} {len(v['i'])}" for k, v in o.sets.items()) or "(no selections)")


# ---------------------------------------------------------------- primitives
def place(ctx, a, mesh, default):
    name, at = a.str("name", default), a.vec("at", 3, [0, 0, 0])
    rot, sc = a.vec("rot", 3, None), a.vec("scale", 3, None)
    matn, col = a.str("mat", "default"), a.str("color")
    P = mesh.positions.astype(np.float64)
    if sc:
        P = P * np.asarray(sc)
    if rot:
        P = P @ rotation_matrix(rot).T
    mesh = mesh.replace(positions=P + np.asarray(at))
    if col and matn == "default":
        matn = name
    if col or matn != "default":
        ctx.material(matn, color=parse_color(col) if col else None)
    o = ctx.add(name, mesh, [matn], {matn: matn}, replace=a.bool("replace", False))
    ctx.say(f"{o.name}: {len(mesh.positions)} verts, {len(mesh.faces)} tris")


@command("box")
def cmd_box(ctx, a):
    size, seg = a.vec("size", 3, [1, 1, 1]), [int(x) for x in a.vec("seg", 3, [1, 1, 1])]
    rad = a.num("round|bevel", 0.0)                                   # round=R: true rounded edges/corners; rseg=N segments per 45 deg of the arc
    place(ctx, a, prims.rbox(size, rad, a.int("rseg", 2), seg) if rad > 0 else prims.box(size, seg), "box")


@command("sphere")
def cmd_sphere(ctx, a):
    place(ctx, a, prims.sphere(a.vec("r|radius", 3, [0.5] * 3), a.int("seg", 6)), "sphere")


@command("cylinder")
def cmd_cyl(ctx, a):
    r = a.num("r", 0.5)
    place(ctx, a, prims.cylinder(r, a.num("h", 1), a.int("seg", 16), a.int("rings", 1), a.num("rtop", r), a.bool("cap", True)), "cylinder")


@command("cone")
def cmd_cone(ctx, a):
    place(ctx, a, prims.cylinder(a.num("r", 0.5), a.num("h", 1), a.int("seg", 16), a.int("rings", 1), 1e-3, a.bool("cap", True)), "cone")


@command("capsule")
def cmd_capsule(ctx, a):
    place(ctx, a, prims.capsule(a.num("r", 0.25), a.num("h", 1), a.int("seg", 16), a.int("dome", 4)), "capsule")


@command("torus")
def cmd_torus(ctx, a):
    place(ctx, a, prims.torus(a.num("major|R", 0.5), a.num("minor|r", 0.15), a.int("seg", 32), a.int("rseg", 14)), "torus")


@command("plane")
def cmd_plane(ctx, a):
    place(ctx, a, prims.plane(a.vec("size", 2, [1, 1]), [int(x) for x in a.vec("seg", 2, [1, 1])]), "plane")


@command("tube")
def cmd_tube(ctx, a):
    raw = a.str("pts|path")
    if not raw:
        fail('tube pts="x,y,z x,y,z ..." r=0.1[,0.08,...] [sides=12 rings=16 cap=1]  (smooth spline through the points)')
    pts = []
    for s in raw.split():
        v = [float(x) for x in s.split(",")]
        if len(v) != 3:
            fail(f"tube: bad point '{s}' (need x,y,z)")
        pts.append(v)
    place(ctx, a, prims.tube(pts, a.vec("r", 0, [0.1], False), a.int("sides", 12), a.int("rings", 16), a.bool("cap", True)), "tube")


@command("lathe")
def cmd_lathe(ctx, a):
    raw = a.str("profile")
    if not raw:
        fail('lathe profile="y,r y,r ..." [seg=24]  (heights ascending, radii > 0; the ends are capped)')
    pr = [[float(x) for x in s.split(",")] for s in raw.split()]
    if any(len(p) not in (2, 3) for p in pr):
        fail("lathe: each profile point is y,r")
    m = lathe(pr, a.int("seg", 24), "lathe", a.bool("cap", True))
    lv = a.int("subdiv", 0)
    place(ctx, a, tools.subdivide(m, lv) if lv else m, "lathe")


# ---------------------------------------------------------------- editing
def _xform(ctx, a, build, what):
    o = ctx.obj(a)
    sel = ctx.sel_name(a)
    vm = ctx.vmask(o, sel)
    radius, kind = a.num("falloff|soft", 0.0), a.enum("fall", tools.FALLOFFS, "smooth")
    sym, tol = a.enum("sym", tuple(AX), None), a.num("symtol", 0.002)
    piv = a.vec("pivot", 3, None)
    m = o.mesh
    P = m.positions.astype(np.float64)
    pivot = np.asarray(piv) if piv else (P[vm].mean(axis=0) if vm is not None and vm.any() else P.mean(axis=0))
    M = build()
    w1 = tools.soft_weights(m, vm, radius, kind)
    if not sym:
        out = tools.transform_weighted(m, w1, M, pivot)
    else:
        ax = AX[sym]
        vm2 = tools.mirror_vertex_set(m, vm, ax, tol) if vm is not None else None
        w2 = tools.soft_weights(m, vm2, radius, kind)
        R = tools.reflect_m(ax)
        p2 = pivot.copy()
        p2[ax] *= -1
        wa, wb = np.where(w1 >= w2, w1, 0), np.where(w1 < w2, w2, 0)
        out = tools.transform_weighted(tools.transform_weighted(m, wa, M, pivot), wb, R @ M @ R, p2)
    o.mesh = out.replace(name=o.name)
    ctx.say(f"{what} {o.name}" + (f" ({int(vm.sum())} verts{', falloff ' + str(radius) if radius else ''})" if vm is not None else "") + (f" sym={sym}" if sym else ""))


@command("move")
def cmd_move(ctx, a):
    by = a.vec("by", 3, None, False)
    if not by:
        fail("move [obj] by=x,y,z [sel=@ falloff=R fall=smooth|linear|sharp|sphere sym=x]")
    _xform(ctx, a, lambda: tools.translate_m(by), "moved")


@command("rot")
def cmd_rot(ctx, a):
    e = a.vec("by|deg", 3, None, False)
    if not e:
        fail("rot [obj] by=rx,ry,rz (degrees) [pivot= sel=@ falloff= sym=]")
    _xform(ctx, a, lambda: tools.euler_m(e), "rotated")


@command("scale")
def cmd_scale(ctx, a):
    s = a.vec("by", 3, None)
    if not s:
        fail("scale [obj] by=s | sx,sy,sz [pivot= sel=@ falloff= sym=]")
    _xform(ctx, a, lambda: tools.scale_m(s), "scaled")


def _keep_sel(ctx, o, name, faces):
    for k in list(o.sets):
        if o.sets[k]["t"] != "f":
            del o.sets[k]
    if name:
        ctx.set_sel(o, name, "f", faces)


def _slots_keep(o, mesh):
    return mesh.replace(name=o.name)


@command("extrude")
def cmd_extrude(ctx, a):
    o = ctx.obj(a)
    name = ctx.sel_name(a)
    faces = ctx.fidx(o, name, "extrude")
    dist, sc, steps = a.num("dist|d", 0.1), a.num("scale", 1.0), a.int("steps", 1)
    m = o.mesh
    for _ in range(steps):
        m = tools.extrude(m, faces, dist / steps, sc ** (1 / steps))
    o.mesh = m.replace(name=o.name)
    _keep_sel(ctx, o, name, faces)
    ctx.say(f"extruded {len(faces)} faces by {dist} -> {len(m.faces)} tris")


@command("inset")
def cmd_inset(ctx, a):
    o = ctx.obj(a)
    name = ctx.sel_name(a)
    faces = ctx.fidx(o, name, "inset")
    o.mesh = tools.inset(o.mesh, faces, a.num("t", 0.25), a.num("depth", 0.0)).replace(name=o.name)
    _keep_sel(ctx, o, name, faces)
    ctx.say(f"inset {len(faces)} faces -> {len(o.mesh.faces)} tris")


@command("subdiv")
def cmd_subdiv(ctx, a):
    o = ctx.obj(a)
    lv = a.int("levels|n", 1)
    if not 1 <= lv <= 5:
        fail("levels must be 1..5")
    if len(o.mesh.faces) * 4 ** lv > 4_000_000:
        fail(f"subdiv would create ~{len(o.mesh.faces) * 4 ** lv} triangles; too large")
    ctx.set_mesh(o, tools.subdivide(o.mesh, lv))
    n = len(o.mesh.faces)
    ctx.say(f"subdiv x{lv}: {n} tris" + (f"  WARNING: exceeds the realtime budget {ctx.scene.budget['triangles']}" if ctx.scene.mode == "realtime" and n > ctx.scene.budget["triangles"] else ""))


@command("smooth")
def cmd_smooth(ctx, a):
    o = ctx.obj(a)
    vm = ctx.vmask(o, ctx.sel_name(a))
    w = tools.soft_weights(o.mesh, vm, a.num("falloff", 0.0))
    it, lam, mu, pin = a.int("iters|n", 2), a.num("lambda", 0.5), a.num("mu", -0.53), a.bool("pin", True)
    o.mesh = tools.smooth(o.mesh, w, it, lam, mu, pin).replace(name=o.name)
    ctx.say(f"smoothed {o.name} x{it}")


@command("mirror")
def cmd_mirror(ctx, a):
    o = ctx.obj(a)
    ax = AX[a.enum("axis", tuple(AX), "x")]
    keep, at, eps, force = a.enum("keep", ("pos", "neg"), None), a.num("at", 0.0), a.num("eps", 1e-5), a.bool("force", False)
    if not keep and not force:
        d = o.mesh.positions[:, ax] - at
        if (d < -1e-4).any() and (d > 1e-4).any():
            fail(f"'{o.name}' already spans both sides of {'xyz'[ax]}={at}. Use keep=pos|neg to mirror one half, or force=1.")
    ctx.set_mesh(o, tools.mirror(o.mesh, ax, at, eps, keep))
    ctx.say(f"mirrored {o.name}: {len(o.mesh.faces)} tris (seam welded, symmetric topology)")


@command("weld")
def cmd_weld(ctx, a):
    o = ctx.obj(a)
    before = len(o.mesh.positions)
    ctx.set_mesh(o, o.mesh.clean(a.num("eps", 1e-4)))
    ctx.say(f"welded {before - len(o.mesh.positions)} vertices")


@command("delete")
def cmd_delete(ctx, a):
    o = ctx.obj(a)
    f = ctx.fidx(o, ctx.sel_name(a), "delete")
    ctx.set_mesh(o, tools.delete_faces(o.mesh, f))
    ctx.say(f"deleted {len(f)} faces")


@command("fixnormals")
def cmd_fixnormals(ctx, a):
    o = ctx.obj(a)
    m, n = tools.fix_winding(o.mesh)
    o.mesh = m.replace(name=o.name)
    ctx.say(f"fixed {n} face windings")


@command("flip")
def cmd_flip(ctx, a):
    o = ctx.obj(a)
    sel = ctx.sel_name(a)
    F = o.mesh.faces.copy()
    f = ctx.fidx(o, sel, "flip") if sel else np.arange(len(F))
    F[f] = F[f][:, ::-1]
    o.mesh = o.mesh.replace(faces=F, uv=None if o.mesh.uv is None else _flip_uv(o.mesh.uv, f))
    ctx.say(f"flipped {len(f)} faces")


def _flip_uv(uv, f):
    uv = uv.copy()
    uv[f] = uv[f][:, ::-1]
    return uv


@command("triangulate")
def cmd_tri(ctx, a):
    o = ctx.obj(a)
    ctx.say(f"{o.name} is already an all-triangle mesh ({len(o.mesh.faces)} tris)")


@command("merge")
def cmd_merge(ctx, a):
    names = list(a.pos)
    if len(names) < 2:
        fail("merge A B [C..] name=OUT [keep=1]")
    a.pos.clear()
    objs = []
    for n in names:
        if n not in ctx.scene.objs:
            fail(f"no object '{n}'")
        objs.append(ctx.scene.objs[n])
    skinned = {o.mesh.weights is not None for o in objs}
    if len(skinned) > 1:
        fail("cannot merge skinned and unskinned objects; run `skin auto` after merging (or skin all of them)")
    slots, slot_mat, mesh = [], {}, None
    for o in objs:
        remap = []
        for s in o.slots:
            key = (s, o.material_of(s))
            nm = s if s not in slots or slot_mat.get(s) == key[1] else f"{s}.{o.name}"
            if nm not in slots:
                slots.append(nm)
            slot_mat[nm] = key[1]
            remap.append(slots.index(nm))
        m = o.mesh.replace(material_ids=np.asarray(remap)[ctx.face_slots(o)], uv=None)
        mesh = m if mesh is None else mesh.merged(m)
    out = a.str("name", names[0])
    if not a.bool("keep", False):
        for n in names:
            del ctx.scene.objs[n]
    ctx.add(out, mesh, slots, slot_mat, replace=True)
    ctx.say(f"merged {'+'.join(names)} -> {out} ({len(mesh.faces)} tris, shells={tools.shells(mesh)[0]})")


@command("split")
def cmd_split(ctx, a):
    o = ctx.obj(a)
    cnt, lab = tools.shells(o.mesh)
    if cnt < 2:
        ctx.say("only one shell")
        return
    for k in range(cnt):
        ctx.add(f"{o.name}_{k + 1}", tools.extract_faces(o.mesh, np.flatnonzero(lab == k)), list(o.slots), dict(o.slot_mat), activate=False, replace=True)
    del ctx.scene.objs[o.name]
    ctx.say(f"split into {cnt} objects")


@command("solidify")
def cmd_solidify(ctx, a):
    o = ctx.obj(a)
    ctx.set_mesh(o, tools.solidify(o.mesh, a.num("t|thick", 0.01), a.num("offset", -1.0)))
    ctx.say(f"solidified: {len(o.mesh.faces)} tris")


@command("offset")
def cmd_offset(ctx, a):
    o = ctx.obj(a)
    vm = ctx.vmask(o, ctx.sel_name(a))
    o.mesh = tools.offset_normals(o.mesh, tools.soft_weights(o.mesh, vm, a.num("falloff", 0.0)), a.num("d|dist", 0.01)).replace(name=o.name)
    ctx.say("offset along normals")


@command("clothe")
def cmd_clothe(ctx, a):
    """Shell offset from a body region: editable, swappable outfits. Inherits the body's skin weights."""
    body = ctx.obj(a)
    faces = ctx.fidx(body, ctx.sel_name(a), "clothe")
    sel_mask = np.zeros(len(body.mesh.faces), bool)
    sel_mask[faces] = True
    sel_mask, fixed = tools.drop_bowties(body.mesh, sel_mask)      # pinch points would become non-manifold edges when solidified
    faces = np.flatnonzero(sel_mask)
    name, off, th, it = a.str("name", "cloth"), a.num("offset", 0.008), a.num("thick", 0.004), a.int("smooth", 1)
    matn, col = a.str("mat", "cloth"), a.str("color")
    m = tools.extract_faces(body.mesh, faces).replace(material_ids=None, uv=None)
    m = tools.offset_normals(m, None, off + th)
    if a.int("border", 10):                                   # smooth the cut edge of the garment (neckline / cuffs) along its loop
        m = tools.smooth_border(m, a.int("border", 10))
    if it:
        m = tools.smooth(m, None, it, 0.4, -0.42, True)
    if th > 0:
        m = tools.solidify(m, th, -1.0)
    if col or matn not in ctx.scene.mats:
        ctx.material(matn, color=parse_color(col) if col else None)
    o = ctx.add(name, m, [matn], {matn: matn}, activate=False, replace=a.bool("replace", False))
    if body.mesh.weights is not None:
        src = tools.extract_faces(body.mesh, faces)
        j, w = src.joints, src.weights
        n = len(src.positions)
        if len(o.mesh.positions) == 2 * n:
            j, w = np.concatenate((j, j)), np.concatenate((w, w))
        if len(j) == len(o.mesh.positions):
            o.mesh = o.mesh.replace(joints=j, weights=w)
    hidden = ""
    if a.bool("hide", False):                   # game practice: drop the body surface the garment covers (keeps the triangle budget)
        body.mesh = tools.delete_faces(body.mesh, faces).replace(name=body.name)
        body.sets.clear()
        hidden = f"; hid {len(faces)} covered body tris"
    over = ctx.scene.mode == "realtime" and sum(len(x.mesh.faces) for x in ctx.scene.objs.values()) > ctx.scene.budget["triangles"]
    ctx.say(f"clothe -> {o.name}: {len(o.mesh.faces)} tris (offset {off}, thickness {th}){', skinned' if o.mesh.weights is not None else ''}{hidden}"
            + (f"; repaired {fixed} faces at pinch points" if fixed else "")
            + ("  WARNING: scene is over the realtime budget; use thick=0 hide=1 for single-layer game garments" if over else ""))


@command("deform")
def cmd_deform(ctx, a):
    o = ctx.obj(a)
    kind = a.pos[0] if a.pos else None
    if kind not in ("bend", "twist", "taper", "stretch"):
        fail("deform bend|twist|taper|stretch [obj] axis=y amount=.. [lo= hi= dir=x pivot= sel=@ falloff=]  (bend/twist degrees; taper/stretch scale delta)")
    a.pos.pop(0)
    ax = AX[a.enum("axis", tuple(AX), "y")]
    P = o.mesh.positions
    lo, hi, amount = a.num("lo", float(P[:, ax].min())), a.num("hi", float(P[:, ax].max())), a.num("amount")
    if amount is None:
        fail("deform needs amount=")
    d = a.enum("dir", tuple(AX), None)
    D = AX[d] if d else (ax + 1) % 3
    if D == ax:
        fail("dir must differ from axis")
    vm = ctx.vmask(o, ctx.sel_name(a))
    w = tools.soft_weights(o.mesh, vm, a.num("falloff", 0.0))
    o.mesh = tools.deform(o.mesh, kind, ax, amount, lo, hi, w, D, a.vec("pivot", 3, [0, 0, 0])).replace(name=o.name)
    ctx.say(f"{kind} {amount} along {'xyz'[ax]} [{lo:.3f}..{hi:.3f}]")


@command("sculpt")
def cmd_sculpt(ctx, a):
    o = ctx.obj(a)
    brush = a.enum("brush", ("grab", "inflate", "smooth", "pinch", "flatten"), "grab")
    at = a.vec("at", 3, None, False)
    if not at:
        fail("sculpt brush=grab|inflate|smooth|pinch|flatten at=x,y,z radius=R [strength=0.5 dir=dx,dy,dz to=x,y,z sym=x falloff=smooth]")
    to, radius, strength = a.vec("to", 3, None, False), a.num("radius|r", 0.1), a.num("strength", 0.5)
    direction, kind, sym = a.vec("dir", 3, [0, 0, 0], False), a.enum("falloff", ("smooth", "linear", "sharp", "sphere"), "smooth"), a.enum("sym", tuple(AX), None)
    m = o.mesh
    P = m.positions.astype(np.float64)
    A = tools.adjacency(m)
    at, direction = np.asarray(at, float), np.asarray(direction, float)
    dabs = max(2, int(np.ceil(np.linalg.norm(np.asarray(to) - at) / (radius * 0.3)))) if to else 1
    hits = 0
    for k in range(dabs):
        c = at + (np.asarray(to) - at) * (k / (dabs - 1)) if to else at
        s = strength / (np.sqrt(dabs) if dabs > 1 else 1)
        vn = type(m)(P, m.faces).vertex_normals().astype(np.float64)
        hits += tools.sculpt_dab(P, vn, A, c, radius, s, brush, direction / dabs, kind)
        if sym:
            c2, d2 = c.copy(), (direction / dabs).copy()
            c2[AX[sym]] *= -1
            d2[AX[sym]] *= -1
            hits += tools.sculpt_dab(P, type(m)(P, m.faces).vertex_normals().astype(np.float64), A, c2, radius, s, brush, d2, kind)
    o.mesh = m.replace(positions=P)
    ctx.say(f"sculpt {brush}: {hits} vertex hits")


@command("simplify")
def cmd_simplify(ctx, a):
    o = ctx.obj(a)
    target = a.int("tris", ctx.scene.budget["triangles"])
    before = len(o.mesh.faces)
    if before <= target:
        ctx.say(f"{o.name}: {before} tris already within {target}")
        return
    o.mesh = core_simplify(o.mesh, target).replace(name=o.name)
    for k in list(o.sets):
        del o.sets[k]
    ctx.say(f"simplified {o.name}: {before} -> {len(o.mesh.faces)} tris (QEM edge collapse; materials/UV/skin transferred)")
