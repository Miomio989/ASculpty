"""Persistent project: scene metadata (JSON) + content-addressed mesh blobs (.npz).

Undo/redo are lists of scene states; unchanged meshes are shared by hash, so history is cheap and survives
between CLI invocations (the agent works in many separate calls).
"""
import hashlib
import io
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .errors import SculptError
from .mesh import Mesh, Skeleton
from .profiles import Budget

MAX_UNDO = 120
TIERS = {"ps2": 3500, "psp": 4500, "mobile": 5000, "hl2": 7000, "oblivion": 8000}


def mesh_digest(mesh: Mesh) -> str:
    h = hashlib.sha1(mesh.name.encode())
    for key in ("positions", "faces", "uv", "material_ids", "joints", "weights"):
        a = getattr(mesh, key)
        h.update(key.encode())
        if a is not None:
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def mesh_to_bytes(mesh: Mesh) -> bytes:
    arrays = {k: getattr(mesh, k) for k in ("positions", "faces", "uv", "material_ids", "joints", "weights") if getattr(mesh, k) is not None}
    buf = io.BytesIO()
    np.savez_compressed(buf, name=np.array(mesh.name), **arrays)
    return buf.getvalue()


def mesh_from_bytes(data: bytes) -> Mesh:
    z = np.load(io.BytesIO(data), allow_pickle=False)
    kw = {k: z[k] for k in ("uv", "material_ids", "joints", "weights") if k in z.files}
    return Mesh(z["positions"], z["faces"], name=str(z["name"]), **kw)


class Obj:
    """A named mesh + metadata. Assigning `.mesh` marks it dirty (new hash on next seal)."""

    def __init__(self, name, mesh, slots=None, slot_mat=None, visible=True, sets=None, tex=None, digest=None):
        self.name, self._mesh, self.hash = name, mesh, digest
        self.slots = list(slots or ["default"])      # material slot (region) names; material_ids index into this
        self.slot_mat = dict(slot_mat or {})         # slot name -> scene material name (default: same as slot, else 'default')
        self.visible, self.sets, self.tex = visible, dict(sets or {}), dict(tex or {})

    @property
    def mesh(self):
        return self._mesh

    @mesh.setter
    def mesh(self, m):
        self._mesh, self.hash = m, None

    def material_of(self, slot):
        return self.slot_mat.get(slot, "default")


class Scene:
    def __init__(self):
        self.name, self.mode, self.seed = "untitled", "realtime", 1
        self.budget = asdict(Budget())
        self.active, self.objs = None, {}
        self.mats = {"default": {"name": "default", "color": "#b8a48a", "metallic": 0.0, "roughness": 0.8, "texture": None, "alpha": "OPAQUE"}}
        self.blobs, self.rig, self.pose = {}, None, {}

    def to_meta(self):
        return {"name": self.name, "mode": self.mode, "seed": self.seed, "budget": self.budget, "active": self.active,
                "mats": self.mats, "blobs": self.blobs, "rig": self.rig, "pose": self.pose,
                "objs": [{"name": o.name, "hash": o.hash, "slots": o.slots, "slot_mat": o.slot_mat, "vis": o.visible,
                          "sets": o.sets, "tex": o.tex} for o in self.objs.values()]}

    @staticmethod
    def from_meta(meta, load):
        s, m = Scene(), json.loads(json.dumps(meta))
        for k in ("name", "mode", "seed", "budget", "active", "mats", "blobs", "rig", "pose"):
            setattr(s, k, m[k])
        for o in m["objs"]:
            s.objs[o["name"]] = Obj(o["name"], load(o["hash"]), o["slots"], o["slot_mat"], o["vis"], o["sets"], o["tex"], o["hash"])
        return s

    def skeleton(self):
        r = self.rig
        return Skeleton(tuple(r["names"]), tuple(r["parents"]), np.array(r["positions"], float)) if r else None


class Project:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.cache, self.pending, self.state, self.scene = {}, {}, None, None

    @property
    def state_file(self):
        return self.dir / "state.json"

    @staticmethod
    def exists(directory):
        return (Path(directory) / "state.json").exists()

    @classmethod
    def create(cls, directory, scene, force=False):
        p = cls(directory)
        if p.state_file.exists() and not force:
            raise SculptError("PROJECT_EXISTS", f"a project already exists in {directory}", "pass force=1 to overwrite it")
        p.scene, p.state = scene, {"v": 1, "undo": [], "redo": []}
        p.seal()
        p.state["cur"] = scene.to_meta()
        for f in (p.dir / "blobs").glob("*.npz") if (p.dir / "blobs").exists() else []:
            f.unlink()
        p.save()
        return p

    @classmethod
    def open(cls, directory):
        p = cls(directory)
        if not p.state_file.exists():
            raise SculptError("NO_PROJECT", f"no project in {directory}", "create one with `asculpty new` (or pass -p DIR)")
        p.state = json.loads(p.state_file.read_text())
        p.scene = Scene.from_meta(p.state["cur"], p.load_mesh)
        return p

    def load_mesh(self, digest):
        if digest in self.cache:
            return self.cache[digest]
        if digest in self.pending:
            m = mesh_from_bytes(self.pending[digest])
        else:
            f = self.dir / "blobs" / f"{digest}.npz"
            if not f.exists():
                raise SculptError("MISSING_BLOB", f"project data is missing mesh blob {digest}")
            m = mesh_from_bytes(f.read_bytes())
        self.cache[digest] = m
        return m

    def seal(self):
        """Hash every changed mesh; sealed meshes are immutable and shared with history."""
        for o in self.scene.objs.values():
            if o.hash is None:
                d = mesh_digest(o.mesh)
                if d not in self.cache:
                    self.cache[d], self.pending[d] = o.mesh, mesh_to_bytes(o.mesh)
                o.hash = d

    def restore(self, meta):
        self.scene = Scene.from_meta(meta, self.load_mesh)
        self.state["cur"] = meta

    def push_undo(self, label, before):
        self.state["undo"].append({"label": label, "meta": before})
        del self.state["undo"][:-MAX_UNDO]
        self.state["redo"] = []

    def _step(self, n, src, dst):
        done = 0
        while n > 0 and self.state[src]:
            e = self.state[src].pop()
            self.state[dst].append({"label": e["label"], "meta": self.state["cur"]})
            self.restore(e["meta"])
            n, done = n - 1, done + 1
        return done

    def undo(self, n=1):
        return self._step(n, "undo", "redo")

    def redo(self, n=1):
        return self._step(n, "redo", "undo")

    def save(self):
        blobs = self.dir / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.state)
        used = set(re.findall(r'"hash": "([0-9a-f]{40})"', text))
        for h in used & set(self.pending):
            (blobs / f"{h}.npz").write_bytes(self.pending[h])
        for f in blobs.glob("*.npz"):
            if f.stem not in used:
                f.unlink()
        self.pending.clear()
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(self.state_file)


def budget_for(mode, tier=None, tris=None, tex=None):
    if mode == "cgi":
        return asdict(Budget(tris or 250000, 500000, tex or 4096, 256, 4))
    t = tris or TIERS.get(tier, 6000)
    return asdict(Budget(t, int(t * 2), tex or 1024 if t > 5000 else tex or 512, 64, 4))
