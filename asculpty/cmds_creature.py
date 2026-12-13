"""Commands for creatures: `membrane` (wings, capes, fins) and `scales` (reptile / demon hide)."""
import numpy as np

from . import creature, tools
from .args import fail
from .session import command


def _pts(raw, what):
    out = []
    for s in raw.split():
        v = [float(x) for x in s.split(",")]
        if len(v) != 3:
            fail(f"{what}: bad point '{s}' (need x,y,z)")
        out.append(v)
    return out


@command("membrane")
def cmd_membrane(ctx, a):
    """membrane name= ribs="x,y,z x,y,z .. | x,y,z .. | .." [mat=] [rows=16 cols=7 scallop=0.22 lead=0 billow=0.05 toward=0,0,1 thick=0.004 u0=0.05] [sym=x]"""
    raw = a.str("ribs")
    if not raw:
        fail('membrane name=wing ribs="W S | W t1 | W t2 | W H" (each rib = space-separated x,y,z points from the common root W; ribs separated by |)')
    ribs = [_pts(r, "membrane") for r in raw.split("|") if r.strip()]
    name = a.str("name", "membrane")
    mat = a.str("mat", "membrane")
    mesh = creature.membrane_mesh(ribs, a.int("rows", 16), a.int("cols", 7), a.num("scallop", 0.22), a.num("lead", 0.0), a.num("billow", 0.05),
                                  a.vec("toward", 3, [0, 0, 1], False), a.num("thick", 0.004), a.num("u0", 0.05), name)
    ctx.material(mat)
    ctx.uniq(name, a.bool("replace", False))
    o = ctx.add(name, mesh, [mat], {mat: mat}, replace=a.bool("replace", False))
    if a.str("sym") == "x":                                              # mirrored twin, mirror-image winding kept outward
        mm = mesh.replace(positions=mesh.positions * np.array([-1, 1, 1], np.float32), faces=mesh.faces[:, ::-1], name=name + "_r")
        ctx.add(name + "_r", mm, [mat], {mat: mat}, activate=False, replace=a.bool("replace", False))
        ctx.say(f"{name}_r: mirrored twin")
    ctx.say(f"{o.name}: {len(mesh.faces)} tris, closed membrane, shells={tools.shells(mesh)[0]}")


@command("scales")
def cmd_scales(ctx, a):
    """scales [OBJ] [slot=a,b] size=0.03 depth=0.004 [flow=0,-1,0 seed=1 jitter=0.85 bevel=0.3 groove=MAT]: shingled scale hide as real displacement."""
    if a.pos and a.pos[0] not in ctx.scene.objs:
        fail(f"scales: no object '{a.pos[0]}'. Objects: {' '.join(ctx.names()) or '(none)'}")
    o = ctx.obj(a)
    m = o.mesh
    size, depth = a.num("size", 0.03), a.num("depth", 0.004)
    P = m.positions.astype(np.float64)
    N = m.vertex_normals().astype(np.float64)
    ids = ctx.face_slots(o)
    slot_arg = a.str("slot|slots")
    if slot_arg:
        want = [o.slots.index(s) for s in slot_arg.split(",") if s in o.slots]
        if not want:
            fail(f"scales: none of the slots '{slot_arg}' exist on '{o.name}' (slots: {' '.join(o.slots)})")
        fmask = np.isin(ids, want)
    else:
        fmask = np.ones(len(m.faces), bool)
    inc = np.bincount(m.faces.ravel(), minlength=len(P)).astype(float)
    wsel = np.bincount(m.faces[fmask].ravel(), minlength=len(P)) / np.maximum(inc, 1)     # fraction of incident faces inside the region (soft edge)
    vm = wsel > 0
    h, e = creature.scale_height(P[vm], N[vm], size, a.vec("flow", 3, [0, -1, 0], False), a.int("seed", 1), a.num("jitter", 0.85), a.num("bevel", 0.3))
    disp = np.zeros(len(P))
    disp[vm] = (h - 0.5) * depth * wsel[vm]
    new = m.replace(positions=(P + N * disp[:, None]).astype(np.float32))
    groove = a.str("groove")
    if groove:
        ctx.material(groove)
        k = ctx.slot(o, groove)
        o.slot_mat[groove] = groove
        ev = np.ones(len(P))
        ev[vm] = e
        fe = ev[m.faces].mean(axis=1)
        nid = ids.copy()
        nid[fmask & (fe < a.num("groovewidth", 0.16))] = k
        new = new.replace(material_ids=nid)
    ctx.set_mesh(o, new)
    ctx.say(f"scales {o.name}: {int(vm.sum())} verts, size={size} depth={depth}")
