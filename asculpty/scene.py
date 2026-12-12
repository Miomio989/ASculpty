"""Versioned, deterministic JSON projects and atomic agent operations."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .character import generate_warden
from .errors import SculptError
from .export import atomic_bytes, texture_bytes
from .materials import Material
from .mesh import Skeleton
from .operations import lathe, sweep, transform
from .profiles import Budget, get_profile
from .simplify import simplify
from .surface import Field
from .validation import audit

KINDS = ("warden", "lathe", "sweep", "box", "ellipsoid")
TOP_KEYS = {"schema_version", "name", "mode", "budget", "coordinate_system", "materials", "objects"}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}$")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    path = Path(path)
    if path.stat().st_size > 2_000_000:
        raise SculptError("FILE_TOO_LARGE", "Project and batch files are limited to 2 MB")
    try:
        return json.loads(path.read_text(), object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as exc:
        raise SculptError("INVALID_JSON", f"{path}: {exc}") from None


@dataclass
class Compiled:
    meshes: list
    materials: list
    skeleton: Skeleton | None
    metadata: dict


class Project:
    def __init__(self, path: Path, data: dict):
        self.path = Path(path).resolve()
        self.data = data
        self.validate()

    @classmethod
    def new(cls, path: Path, mode="realtime", preset="warden", triangles=None, texture_size=None):
        profile = get_profile(mode)
        changes = {}
        if triangles is not None:
            changes["triangles"] = triangles
        if texture_size is not None:
            changes["texture_size"] = texture_size
        budget = Budget(**{**profile.budget.__dict__, **changes})
        data = {"schema_version": 1, "name": "Wayfarer" if preset == "warden" else "Untitled",
                "mode": mode, "budget": budget.__dict__.copy(),
                "coordinate_system": {"unit": "meters", "up": "+Y", "forward": "-Z"},
                "materials": {} if preset == "warden" else {"Clay": Material("Clay").as_dict()},
                "objects": [{"name": "hero", "kind": "warden", "options": {}, "transform": {}}] if preset == "warden" else []}
        return cls(path, data)

    @classmethod
    def load(cls, path: Path):
        return cls(path, read_json(Path(path)))

    def validate(self):
        d = self.data
        if not isinstance(d, dict) or set(d) != TOP_KEYS:
            raise SculptError("INVALID_PROJECT", f"Project keys must be exactly: {', '.join(sorted(TOP_KEYS))}")
        if type(d["schema_version"]) is not int or d["schema_version"] != 1:
            raise SculptError("UNSUPPORTED_SCHEMA", "Only schema_version 1 is supported")
        if not isinstance(d["name"], str) or not d["name"]:
            raise SculptError("INVALID_PROJECT", "Project name must be nonempty")
        if d["mode"] not in ("realtime", "cgi"):
            raise SculptError("INVALID_PROJECT", "mode must be realtime or cgi")
        if d["coordinate_system"] != {"unit": "meters", "up": "+Y", "forward": "-Z"}:
            raise SculptError("INVALID_COORDINATES", "ASculpty projects use meters, +Y up and -Z forward")
        try:
            self.budget = Budget(**d["budget"])
        except (TypeError, ValueError) as exc:
            raise SculptError("INVALID_BUDGET", str(exc)) from None
        if not isinstance(d["objects"], list) or len(d["objects"]) > 64:
            raise SculptError("INVALID_PROJECT", "objects must be a list of at most 64 entries")
        names = set()
        for obj in d["objects"]:
            if not isinstance(obj, dict) or set(obj) != {"name", "kind", "options", "transform"}:
                raise SculptError("INVALID_OBJECT", "Object keys: name, kind, options, transform")
            if not isinstance(obj["name"], str) or not NAME.fullmatch(obj["name"]) or obj["name"] in names:
                raise SculptError("INVALID_NAME", "Object names must be unique identifiers of at most 64 characters")
            names.add(obj["name"])
            if obj["kind"] not in KINDS or not isinstance(obj["options"], dict):
                raise SculptError("INVALID_OBJECT", f"{obj['name']}: invalid kind or options")
            if not isinstance(obj["transform"], dict) or set(obj["transform"]) - {"translation", "rotation", "scale", "material"}:
                raise SculptError("INVALID_TRANSFORM", "Transform keys: translation, rotation, scale, material")
        if not isinstance(d["materials"], dict):
            raise SculptError("INVALID_MATERIAL", "materials must be an object")
        for name, values in d["materials"].items():
            try:
                Material(**{**values, "name": name})
            except (TypeError, ValueError, AttributeError) as exc:
                raise SculptError("INVALID_MATERIAL", f"{name}: {exc}") from None

    def save(self, force=False):
        self.validate()
        if self.path.exists() and not force:
            raise SculptError("OUTPUT_EXISTS", f"{self.path} already exists", "Use --force only when replacement is intended")
        atomic_bytes(self.path, (json.dumps(self.data, indent=2, allow_nan=False) + "\n").encode())

    def object(self, name: str):
        for obj in self.data["objects"]:
            if obj["name"] == name:
                return obj
        raise SculptError("OBJECT_NOT_FOUND", f"No object named {name}")

    def apply(self, operation: dict):
        if not isinstance(operation, dict):
            raise SculptError("INVALID_OPERATION", "Each batch operation must be an object")
        op = operation.get("op")
        d = self.data
        if op == "add":
            name, kind = operation.get("name"), operation.get("kind")
            if kind not in KINDS or not isinstance(name, str):
                raise SculptError("INVALID_OPERATION", "add requires a valid name and kind")
            if any(o["name"] == name for o in d["objects"]):
                raise SculptError("DUPLICATE_NAME", f"Object {name} already exists")
            obj = {"name": name, "kind": kind, "options": operation.get("options", {}), "transform": operation.get("transform", {})}
            if "material" in operation:
                obj["transform"]["material"] = operation["material"]
            d["objects"].append(obj)
        elif op == "remove":
            self.object(operation.get("name"))
            d["objects"] = [o for o in d["objects"] if o["name"] != operation["name"]]
        elif op == "transform":
            obj = self.object(operation.get("name"))
            values = operation.get("values", {})
            if not isinstance(values, dict) or set(values) - {"translation", "rotation", "scale"}:
                raise SculptError("INVALID_TRANSFORM", "transform values accept translation, rotation and scale")
            obj["transform"].update(values)
        elif op == "material":
            name = operation.get("name")
            if not isinstance(name, str) or not NAME.fullmatch(name):
                raise SculptError("INVALID_NAME", "Material name must be an identifier")
            values = operation.get("values", {})
            if not isinstance(values, dict) or set(values) - {"color", "metallic", "roughness", "texture", "alpha"}:
                raise SculptError("INVALID_MATERIAL", "Unknown material property")
            d["materials"][name] = {**d["materials"].get(name, Material(name).as_dict()), **values, "name": name}
        elif op == "budget":
            d["budget"].update(operation.get("values", {}))
        elif op == "rename":
            obj = self.object(operation.get("name"))
            new = operation.get("to")
            if not isinstance(new, str) or not NAME.fullmatch(new) or any(o["name"] == new for o in d["objects"]):
                raise SculptError("INVALID_NAME", "New name must be a unique identifier")
            obj["name"] = new
        else:
            raise SculptError("UNKNOWN_OPERATION", f"Unsupported operation: {op}")
        self.validate()

    def run(self, path: Path):
        script = read_json(path)
        operations = script.get("operations") if isinstance(script, dict) else script
        if not isinstance(operations, list) or len(operations) > 1000:
            raise SculptError("INVALID_BATCH", "Batch must be an operation array or {operations: [...]} with at most 1000 entries")
        original = json.dumps(self.data)
        try:
            for operation in operations:
                self.apply(operation)
            self.validate()
        except (SculptError, ValueError, TypeError) as exc:
            self.data = json.loads(original)
            if isinstance(exc, SculptError):
                raise
            raise SculptError("INVALID_BATCH", str(exc)) from None
        self.save(force=True)
        return len(operations)

    def compile(self) -> Compiled:
        meshes, materials, metadata = [], [], []
        skeleton = None
        material_indices = {}
        for obj in self.data["objects"]:
            options = obj["options"]
            if obj["kind"] == "warden":
                if skeleton is not None:
                    raise SculptError("MULTIPLE_RIGS_UNSUPPORTED", "Use one character rig per project; static props may be added freely")
                asset = generate_warden(options, self.budget, self.data["mode"])
                parts, local_materials, skeleton, info = asset.meshes, asset.materials, asset.skeleton, asset.metadata
            else:
                try:
                    if obj["kind"] == "lathe":
                        mesh = lathe(options["profile"], options.get("segments", 24), obj["name"])
                    elif obj["kind"] == "sweep":
                        mesh = sweep(options["points"], options["radii"], options.get("sides", 16), obj["name"])
                    else:
                        size = np.asarray(options.get("size", [1, 1, 1]), dtype=float)
                        if size.shape != (3,) or np.any(size <= 0) or not np.isfinite(size).all():
                            raise ValueError("size must be three positive finite numbers")
                        radius = options.get("radius", .05 if obj["kind"] == "box" else min(size) * .5)
                        field = Field(-size * .75, size * .75, options.get("resolution", 64))
                        if obj["kind"] == "box":
                            field.round_box([0, 0, 0], size, radius)
                        else:
                            field.ellipsoid([0, 0, 0], size * .5)
                        mesh = field.to_mesh(obj["name"])
                    if "triangles" in options:
                        mesh = simplify(mesh, options["triangles"])
                except SculptError:
                    raise
                except (KeyError, TypeError, ValueError) as exc:
                    raise SculptError("INVALID_GENERATOR", f"{obj['name']}: {exc}") from None
                material = Material(obj["transform"].get("material", "Clay"))
                parts, local_materials, info = [mesh], [material], {"generator": obj["kind"]}
            local_to_global = []
            for material in local_materials:
                key = tuple(material.as_dict().items())
                if key not in material_indices:
                    material_indices[key] = len(materials)
                    materials.append(material)
                local_to_global.append(material_indices[key])
            for mesh in parts:
                ids = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(mesh.faces), np.int32)
                mesh = mesh.replace(name=f"{obj['name']}.{mesh.name}", material_ids=np.asarray(local_to_global)[ids])
                mesh = transform(mesh, **{k: v for k, v in obj["transform"].items() if k != "material"})
                meshes.append(mesh)
            if skeleton is not None and obj["kind"] == "warden":
                # Rig root uses the same object transform as its meshes.
                from .mesh import Mesh
                dummy = Mesh(skeleton.positions, [[0, 1, 2]])
                dummy = transform(dummy, **{k: v for k, v in obj["transform"].items() if k != "material"})
                skeleton = Skeleton(skeleton.names, skeleton.parents, dummy.positions)
            metadata.append({"object": obj["name"], **info})
        overrides = self.data["materials"]
        available = {m.name for m in materials}
        for name in overrides:
            if name not in available:
                raise SculptError("MATERIAL_NOT_FOUND", f"No compiled material named {name}")
        materials = [Material(**{**overrides.get(m.name, m.as_dict()), "name": m.name}) for m in materials]
        if not materials:
            materials = [Material(**overrides.get("Clay", Material("Clay").as_dict()))]
        for material in materials:
            texture_bytes(material, self.path.parent, self.budget.texture_size)
        return Compiled(meshes, materials, skeleton, {"objects": metadata, "mode": self.data["mode"]})


def validate_compiled(asset: Compiled, budget: Budget, require_single=False) -> dict:
    reports = [audit(mesh, None, asset.skeleton, require_single=require_single and mesh.name.endswith(".body")) for mesh in asset.meshes]
    triangles = sum(len(mesh.faces) for mesh in asset.meshes)
    vertices = sum(mesh.export_vertex_count() for mesh in asset.meshes)
    bones = len(asset.skeleton.names) if asset.skeleton else 0
    errors = []
    for key, value, limit in (("triangles", triangles, budget.triangles), ("export_vertices", vertices, budget.vertices), ("bones", bones, budget.bones)):
        if value > limit:
            errors.append({"code": "BUDGET_EXCEEDED", "message": f"Scene {key}: {value} > {limit}"})
    return {"ok": all(report["ok"] for report in reports) and not errors,
            "metrics": {"triangles": triangles, "export_vertices": vertices, "bones": bones,
                        "meshes": len(asset.meshes), "materials": len(asset.materials),
                        "budget": budget.__dict__},
            "errors": errors, "meshes": reports, "metadata": asset.metadata,
            "review_required": ["artistic_quality", "reference_match", "texture_seams", "posed_deformation", "target_engine_performance"]}
