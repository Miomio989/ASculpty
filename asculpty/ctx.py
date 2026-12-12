"""Per-command context: object lookup, selections, materials, mesh replacement."""
import difflib
import re

import numpy as np

from .args import fail
from .project import Obj

NAMED = {"red": "#c0392b", "green": "#3c9a4a", "blue": "#3a6fc0", "white": "#f2f2f2", "black": "#1a1a1a", "gray": "#808080", "grey": "#808080",
         "yellow": "#e0c030", "orange": "#e0802a", "purple": "#7a3fa0", "pink": "#e08aa8", "brown": "#6b4428", "skin": "#e8b89a", "clay": "#b9b1a8"}


def parse_color(s):
    c = NAMED.get(str(s).lower(), s)
    if re.fullmatch(r"#[0-9a-fA-F]{3}", c):
        c = "#" + "".join(x * 2 for x in c[1:])
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", c):
        fail(f"color '{s}' must be #rgb, #rrggbb or one of: {' '.join(NAMED)}")
    return c.lower()


def hex_rgb(c):
    return [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]


class Ctx:
    def __init__(self, project, out):
        self.project, self.scene, self.out = project, project.scene, out

    def say(self, s):
        self.out.append(s)

    def names(self):
        return list(self.scene.objs)

    def obj(self, a, optional=False):
        name = a.str("obj|o")
        if name is None and a.pos and a.pos[0] in self.scene.objs:
            name = a.pos.pop(0)
        if name is None:
            name = self.scene.active
        if not name:
            if optional:
                return None
            fail("no object: create one first, or pass obj=NAME")
        if name not in self.scene.objs:
            near = difflib.get_close_matches(name, self.names(), 1)
            fail(f"no object '{name}'" + (f" (did you mean '{near[0]}'?)" if near else "") + f". Objects: {' '.join(self.names()) or '(none)'}")
        return self.scene.objs[name]

    def uniq(self, name, replace=False):
        if not re.fullmatch(r"[\w.\-]+", name):
            fail(f"bad name '{name}' (letters, digits, _ . - only)")
        if name in self.scene.objs and not replace:
            fail(f"object '{name}' already exists (use replace=1, or del it first)")
        return name

    def add(self, name, mesh, slots=None, slot_mat=None, activate=True, replace=False):
        self.uniq(name, replace)
        o = Obj(name, mesh.replace(name=name), slots or ["default"], slot_mat)
        self.scene.objs[name] = o
        if activate:
            self.scene.active = name
        return o

    def material(self, name, **props):
        m = self.scene.mats.setdefault(name, {"name": name, "color": "#b8a48a", "metallic": 0.0, "roughness": 0.8, "texture": None, "alpha": "OPAQUE"})
        m.update({k: v for k, v in props.items() if v is not None})
        return m

    def slot(self, o, name):
        if name not in o.slots:
            o.slots.append(name)
        return o.slots.index(name)

    def set_mesh(self, o, mesh, keep_faces=False):
        """Replace geometry; selections go stale unless face ids were preserved."""
        o.mesh = mesh.replace(name=o.name)
        if mesh.material_ids is None and len(o.slots) > 1:
            pass
        for k in list(o.sets):
            if not keep_faces or o.sets[k]["t"] != "f":
                del o.sets[k]

    # ---- selections: o.sets[name] = {"t": "f"|"v", "i": [ids]} ----
    def sel_name(self, a):
        s = a.str("sel")
        return None if s is None else "sel" if s in ("@", "1", "true") else s

    def get_set(self, o, name):
        if name not in o.sets:
            have = " (has: " + " ".join(o.sets) + ")" if o.sets else " (use `select` first)"
            fail(f"object '{o.name}' has no selection '{name}'{have}")
        return o.sets[name]

    def vmask(self, o, name):
        if not name:
            return None
        s = self.get_set(o, name)
        m = np.zeros(len(o.mesh.positions), bool)
        if s["t"] == "v":
            m[s["i"]] = True
        else:
            m[o.mesh.faces[np.array(s["i"], int)].ravel()] = True
        return m

    def fidx(self, o, name, what="this command", required=True):
        if not name:
            if required:
                fail(f"{what} needs a face selection: `select ...` first, then {what} sel=@")
            return None
        s = self.get_set(o, name)
        if s["t"] == "f":
            idx = np.array([i for i in s["i"] if i < len(o.mesh.faces)], int)
        else:
            vm = np.zeros(len(o.mesh.positions), bool)
            vm[s["i"]] = True
            idx = np.flatnonzero(vm[o.mesh.faces].all(axis=1))
        if required and not len(idx):
            fail(f"{what}: selection '{name}' is empty")
        return idx

    def set_sel(self, o, name, t, idx):
        o.sets[name] = {"t": t, "i": sorted(int(i) for i in idx)}

    def face_slots(self, o):
        m = o.mesh
        return m.material_ids if m.material_ids is not None else np.zeros(len(m.faces), np.int32)
