"""Dependency-light binary glTF 2.0 and OBJ/MTL writers; no hidden skeleton loss."""
import json
import os
import re
import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .errors import SculptError
from .materials import Material
from .mesh import Mesh, Skeleton, unit_rows
from .shading import DEFAULT_CREASE, corner_normals


def atomic_bytes(path: Path, content: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".asculpty-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def texture_bytes(material: Material, root: Path, limit: int) -> bytes | None:
    if material.texture is None:
        return None
    relative = Path(material.texture)
    if relative.is_absolute() or ".." in relative.parts:
        raise SculptError("UNSAFE_TEXTURE_PATH", "Texture paths must stay inside the project directory")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise SculptError("UNSAFE_TEXTURE_PATH", "Texture symlinks cannot escape the project directory")
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError("Only PNG textures are supported")
            if max(image.size) > limit:
                raise ValueError(f"Texture exceeds {limit}px profile limit")
            image.load()
        return path.read_bytes()
    except (OSError, ValueError) as exc:
        raise SculptError("INVALID_TEXTURE", f"{material.name}: {exc}") from None


class GLTF:
    def __init__(self):
        self.document = {"asset": {"version": "2.0", "generator": "ASculpty 0.3.0"},
                         "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
                         "materials": [], "accessors": [], "bufferViews": [], "buffers": []}
        self.buffer = bytearray()

    def view(self, data: bytes, target=None) -> int:
        offset = len(self.buffer)
        self.buffer.extend(data)
        self.buffer.extend(b"\0" * (-len(self.buffer) % 4))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            view["target"] = target
        self.document["bufferViews"].append(view)
        return len(self.document["bufferViews"]) - 1

    def accessor(self, array, kind, target=None, bounds=False, normalized=False):
        array = np.ascontiguousarray(array)
        component_type = {np.dtype("float32"): 5126, np.dtype("uint32"): 5125,
                          np.dtype("uint16"): 5123, np.dtype("uint8"): 5121}[array.dtype]
        accessor = {"bufferView": self.view(array.tobytes(), target), "componentType": component_type,
                    "count": len(array) // 16 if kind == "MAT4" else len(array), "type": kind}
        if normalized:
            accessor["normalized"] = True
        if bounds:
            accessor.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        self.document["accessors"].append(accessor)
        return len(self.document["accessors"]) - 1

    def add_material(self, material: Material, texture: bytes | None):
        pbr = {"baseColorFactor": [*material.rgb(linear=True), 1],
               "metallicFactor": material.metallic, "roughnessFactor": material.roughness}
        if texture is not None:
            image = len(self.document.setdefault("images", []))
            self.document["images"].append({"bufferView": self.view(texture), "mimeType": "image/png"})
            sampler = len(self.document.setdefault("samplers", []))
            self.document["samplers"].append({"magFilter": 9729, "minFilter": 9987,
                                               "wrapS": 10497, "wrapT": 10497})
            tex = len(self.document.setdefault("textures", []))
            self.document["textures"].append({"source": image, "sampler": sampler})
            pbr["baseColorTexture"] = {"index": tex}
        entry = {"name": material.name, "pbrMetallicRoughness": pbr,
                 "alphaMode": material.alpha, "doubleSided": False}
        self.document["materials"].append(entry)
        return len(self.document["materials"]) - 1

    def add_mesh(self, mesh: Mesh, materials: list[int], skeleton_index=None, crease=DEFAULT_CREASE):
        corner_n = corner_normals(mesh.positions, mesh.faces, crease)             # (F,3,3) crease-aware split normals
        primitives = []
        ids = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(mesh.faces), np.int32)
        for material in np.unique(ids):
            faces = mesh.faces[ids == material]
            uv = (mesh.uv[ids == material] if mesh.uv is not None
                  else np.zeros((len(faces), 3, 2), np.float32))
            cn = corner_n[ids == material].reshape(-1, 3)
            keys = np.concatenate((faces.reshape(-1, 1), uv.reshape(-1, 2), cn), axis=1)
            unique_keys, first, inverse = np.unique(np.round(keys.astype(np.float64), 5), axis=0,
                                                    return_index=True, return_inverse=True)
            original = faces.ravel()[first]
            normals = cn[first]
            attributes = {"POSITION": self.accessor(mesh.positions[original], "VEC3", 34962, True),
                          "NORMAL": self.accessor(unit_rows(normals).astype(np.float32), "VEC3", 34962)}
            if mesh.uv is not None:
                attributes["TEXCOORD_0"] = self.accessor(np.clip(unique_keys[:, 1:3], 0, 1).astype(np.float32),
                                                          "VEC2", 34962)
            if skeleton_index is not None and mesh.joints is not None:
                joint_type = np.uint8 if mesh.joints.max() < 256 else np.uint16
                attributes["JOINTS_0"] = self.accessor(mesh.joints[original].astype(joint_type), "VEC4", 34962)
                attributes["WEIGHTS_0"] = self.accessor(mesh.weights[original], "VEC4", 34962)
            primitives.append({"attributes": attributes,
                               "indices": self.accessor(inverse.reshape(-1).astype(np.uint32), "SCALAR", 34963),
                               "material": materials[int(material)], "mode": 4})
        self.document["meshes"].append({"name": mesh.name, "primitives": primitives})
        return len(self.document["meshes"]) - 1

    def add_skeleton(self, skeleton: Skeleton):
        offset = len(self.document["nodes"])
        children = [[] for _ in skeleton.names]
        roots = []
        for i, parent in enumerate(skeleton.parents):
            (children[parent] if parent >= 0 else roots).append(offset + i)
        local_positions = skeleton.local_positions()
        for i, name in enumerate(skeleton.names):
            node = {"name": name, "translation": local_positions[i].tolist()}
            if children[i]:
                node["children"] = children[i]
            self.document["nodes"].append(node)
        inverse_bind = np.tile(np.eye(4, dtype=np.float32), (len(skeleton.names), 1, 1))
        inverse_bind[:, :3, 3] = -skeleton.positions
        accessor = self.accessor(inverse_bind.transpose(0, 2, 1).reshape(-1, 4), "MAT4")
        self.document.setdefault("skins", []).append({"name": "ASculptyBind", "joints": list(range(offset, offset + len(skeleton.names))),
                                                     "inverseBindMatrices": accessor, "skeleton": roots[0]})
        return roots[0], len(self.document["skins"]) - 1

    def finish(self) -> bytes:
        self.document["buffers"] = [{"byteLength": len(self.buffer)}]
        encoded = json.dumps(self.document, separators=(",", ":"), allow_nan=False).encode()
        encoded += b" " * (-len(encoded) % 4)
        binary = bytes(self.buffer)
        length = 12 + 8 + len(encoded) + 8 + len(binary)
        return (struct.pack("<4sII", b"glTF", 2, length) + struct.pack("<I4s", len(encoded), b"JSON")
                + encoded + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def obj_bytes(parts: list[Mesh], materials: list[Material]) -> tuple[bytes, bytes]:
    obj = ["# ASculpty 0.3.0 | meters | Y up | -Z forward", "mtllib model.mtl"]
    mtl = ["# ASculpty metallic/roughness material library"]
    names = []
    for i, material in enumerate(materials):
        name = f"m{i}_" + re.sub(r"[^A-Za-z0-9_-]", "_", material.name)
        names.append(name)
        mtl.extend([f"newmtl {name}", "Kd {:.6f} {:.6f} {:.6f}".format(*tuple(material.rgb())),
                    "Ka 0 0 0", "Ks 0.04 0.04 0.04", f"Ns {(1 - material.roughness) ** 2 * 1000:.4f}",
                    f"Pr {material.roughness:.6f}", f"Pm {material.metallic:.6f}", "d 1", "illum 2"])
        if material.texture:
            mtl.append("map_Kd " + Path(material.texture).as_posix())
    vertex_offset = uv_offset = normal_offset = 0
    for mesh in parts:
        obj.extend([f"o {re.sub(r'[^A-Za-z0-9_-]', '_', mesh.name)}",
                    f"s {'off' if mesh.joints is not None else 1}"])
        obj.extend("v {:.7f} {:.7f} {:.7f}".format(*tuple(p)) for p in mesh.positions)
        cn = corner_normals(mesh.positions, mesh.faces, DEFAULT_CREASE).reshape(-1, 3)
        unique_n, n_inverse = np.unique(np.round(cn, 5), axis=0, return_inverse=True)
        obj.extend("vn {:.7f} {:.7f} {:.7f}".format(*tuple(n)) for n in unique_n)
        n_faces = n_inverse.reshape(-1, 3) + normal_offset + 1
        uv = mesh.uv if mesh.uv is not None else np.zeros((len(mesh.faces), 3, 2), np.float32)
        unique_uv, inverse = np.unique(np.round(uv.reshape(-1, 2), 6), axis=0, return_inverse=True)
        obj.extend("vt {:.7f} {:.7f}".format(*tuple(t)) for t in np.clip(unique_uv, 0, 1))
        ids = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(mesh.faces), np.int32)
        uv_faces = inverse.reshape(-1, 3) + uv_offset + 1
        for material in np.unique(ids):
            obj.append("usemtl " + names[int(material)])
            for face, tex, nrm in zip(mesh.faces[ids == material], uv_faces[ids == material], n_faces[ids == material], strict=False):
                obj.append("f " + " ".join(f"{v + vertex_offset + 1}/{t}/{n}" for v, t, n in zip(face, tex, nrm, strict=False)))
        vertex_offset += len(mesh.positions)
        normal_offset += len(unique_n)
        uv_offset += len(unique_uv)
    return ("\n".join(obj) + "\n").encode(), ("\n".join(mtl) + "\n").encode()


def export(parts: list[Mesh], materials: list[Material], path: Path, skeleton: Skeleton | None = None,
           mode="realtime", texture_root: Path | None = None, texture_limit=4096) -> list[Path]:
    path = Path(path)
    if path.suffix.lower() not in (".glb", ".obj"):
        raise SculptError("UNSUPPORTED_FORMAT", "Choose .glb (portable PBR/skinning) or .obj (static geometry)")
    if not parts:
        raise SculptError("EMPTY_SCENE", "Add an object before exporting")
    if any(mesh.material_ids is not None and (mesh.material_ids.min() < 0 or mesh.material_ids.max() >= len(materials)) for mesh in parts):
        raise SculptError("INVALID_MATERIAL", "A face references an undefined material")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".obj":
        if skeleton or any(mesh.weights is not None for mesh in parts):
            raise SculptError("SKIN_REQUIRES_GLB", "OBJ cannot retain the skeleton; export .glb instead")
        obj, mtl = obj_bytes(parts, materials)
        mtl_path = path.with_suffix(".mtl")
        atomic_bytes(mtl_path, mtl)
        atomic_bytes(path, obj)
        return [path, mtl_path]
    builder = GLTF()
    builder.document["asset"]["extras"] = {"mode": mode, "units": "meters", "up": "+Y", "forward": "-Z"}
    material_ids, textures = [], []
    for material in materials:
        texture = texture_bytes(material, texture_root or path.parent, texture_limit)
        material_ids.append(builder.add_material(material, texture))
        textures.append(texture)
    skeleton_info = builder.add_skeleton(skeleton) if skeleton else None
    for mesh in parts:
        index = builder.add_mesh(mesh, material_ids, skeleton_info[1] if skeleton_info and mesh.weights is not None else None)
        node = {"name": mesh.name, "mesh": index}
        if skeleton_info and mesh.weights is not None:
            node["skin"] = skeleton_info[1]
        builder.document["scenes"][0]["nodes"].append(len(builder.document["nodes"]))
        builder.document["nodes"].append(node)
    if skeleton_info:
        builder.document["scenes"][0]["nodes"].append(skeleton_info[0])
    content = builder.finish()
    # glTF images must refer to buffer views, not filesystem paths. Embed bytes above.
    atomic_bytes(path, content)
    return [path]
